"""Compare returned human reviews against frozen predictions, preserving conflicts."""
from pathlib import Path
import sys, math, shutil, html
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.build_v7_2_target_review import validate_labels as target_validator
from scripts.independent_review import validate_labels as full_validator
from scripts.validate_joint_new_source_v7_5_1 import verify as verify_new
from scripts.export_joint_availability_v7_5_1 import render

QA=ROOT/'data/qa';OLD=QA/'joint-availability-v7-5-1';NEW=QA/'joint-availability-v7-5-1-new-source-v1'
DOWNLOAD=Path('D:/SoftWares/ChromeDownloads')
NAMES={11:'左肩',12:'右肩',13:'左肘',14:'右肘',15:'左腕',16:'右腕'}
STATUS={'visible':'可见','occluded':'遮挡','uncertain':'不确定','out_of_frame':'出画'}
FIELDS={'v7_4':'joint_review_v7_4','v7_5_1':'joint_review_v7_5_1'}


def outcome(status,shown):
    if status=='visible':return 'visible_shown' if shown else 'visible_hidden'
    if status in ('occluded','out_of_frame'):return status+'_shown' if shown else status+'_hidden'
    return 'uncertain_shown' if shown else 'uncertain_hidden'


def summary(rows):
    totals=dict(Counter(r['human_status'] for r in rows));versions={}
    for version in FIELDS:
        counts=Counter(r['outcome'][version] for r in rows)
        versions[version]={k:counts[k] for k in ['visible_shown','visible_hidden','occluded_shown','occluded_hidden','out_of_frame_shown','out_of_frame_hidden','uncertain_shown','uncertain_hidden']}
    return dict(joint_frames=len(rows),human_counts=totals,versions=versions)


def main():
    specs=[('boundary',OLD/'boundary-human-review-4',DOWNLOAD/'joint-availability-v7-5-1-boundary-4-human-reviewed.json',target_validator),
           ('new_source',NEW/'human-review',DOWNLOAD/'joint-availability-v7-5-1-new-source-6-human-reviewed.json',full_validator)]
    loaded={};inputs={}
    def track(p):inputs[p.resolve().as_posix()]=digest(p)
    track(Path(__file__))
    new_dataset=verify_new();old_dataset=read(QA/'independent-v5-occlusion-v1/dataset.json')
    for p in [NEW/'dataset.json',QA/'independent-v5-occlusion-v1/dataset.json',NEW/'run.json',OLD/'entry/evaluation.json']:track(p)
    # Check immutable predictions/packets before making the separate evaluation folder.
    for root,filename in [(NEW,'run-receipt.json'),(NEW,'export-receipt.json'),(OLD,'receipt.json')]:
        receipt=read(root/filename);track(root/filename)
        for group in ['assets','preview_assets']:
            for rel,h in receipt.get(group,{}).items():assert digest(root/rel)==h,(root,rel)
    for name,packet,source,validator in specs:
        t=read(packet/'labels-template.json');d=validator(read(source),t);track(source);track(packet/'labels-template.json');loaded[name]=d
        for rel,h in read(packet/'receipt.json')['assets'].items():assert digest(packet/rel)==h,rel
        for f,e in zip(d['frames'],t['frames']):assert digest(packet/e['image'])==f['image_sha256']
    out=OLD/('returned-review-'+digest(specs[0][2])[:10]+'-'+digest(specs[1][2])[:10]);out.mkdir(exist_ok=False)
    for name,packet,source,_ in specs:shutil.copyfile(source,out/(name+'-human-reviewed.json'))
    prior_path=QA/'joint-availability-v7-3/target-human-evaluation-8fb07838d299/evaluation.json';track(prior_path)
    prior={(r['clip_id'],r['index'],r['joint']):r for r in read(prior_path)['combined_rows']}
    results={};renders=[];sections=[];conflicts=[]
    for name,packet,source,_ in specs:
        d=loaded[name];rows=[]
        for cid in dict.fromkeys(f['clip_id'] for f in d['frames']):
            s=next(s for s in (old_dataset if name=='boundary' else new_dataset)['clips'] if s['id']==cid)
            track(ROOT/s['path']);assert digest(ROOT/s['path'])==s['sha256']
            p=OLD/'entry'/cid/'frames.json' if name=='boundary' else NEW/'results'/cid/'frames.json';track(p);frames=read(p)['frames'];labels={}
            for f in d['frames']:
                if f['clip_id']!=cid:continue
                i=f['frame_index'];model=frames[i];assert abs(model['t']-f['t'])<1e-6 and f['source_sha256']==s['sha256']
                labels[i]=dict(joints=f['joints'])
                for key,h in f['joints'].items():
                    j=int(key);xy=[model['landmarks'][j][k]*f[['width','height'][k]] for k in range(2)] if model['landmarks'] is not None else None
                    error=math.dist(xy,h['xy']) if xy is not None and h['status']=='visible' else None
                    available={v:bool(model[field][key]['review_available']) for v,field in FIELDS.items()}
                    row=dict(clip_id=cid,index=i,t=f['t'],joint=j,joint_name=NAMES[j],human_status=h['status'],human_xy=h['xy'],human_uncertainty_px=h['uncertainty_px'],
                        available=available,outcome={v:outcome(h['status'],a) for v,a in available.items()},model_xy=xy,coordinate_error_px=error,
                        reasons={v:model[field][key]['reasons'] for v,field in FIELDS.items()},states={v:model[field][key]['state'] for v,field in FIELDS.items()})
                    if name=='boundary':
                        old=prior[(cid,i,j)];conflict=old['human_status']!=h['status'];row.update(prior_human_status=old['human_status'],prior_human_xy=old['human_xy'],status_conflict=conflict,
                            prior_to_current_click_distance_px=math.dist(old['human_xy'],h['xy']) if old['human_xy'] is not None and h['xy'] is not None else None)
                        if conflict:conflicts.append(dict(clip_id=cid,index=i,joint=j,prior_status=old['human_status'],submitted_status=h['status'],resolution='PENDING_HUMAN_ADJUDICATION'))
                    rows.append(row)
            renders.append(dict(clip_id=cid,**render(s,frames,labels,out/'preview'/cid,set(labels))))
            cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>{html.escape(s["title"])} · 第 {i} 帧</figcaption></figure>' for i in labels)
            sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：本次人工标注（粉色十字）；中：V7.4；右：V7.5.1。原片完整播放，仅复核帧带人工标记。</p>{cards}')
        results[name]=dict(summary=summary(rows),by_clip={cid:summary([r for r in rows if r['clip_id']==cid]) for cid in dict.fromkeys(r['clip_id'] for r in rows)},rows=rows,
            reviewer=d['reviewer'],human_review_sha256=digest(source),duplicate_targets=name=='boundary')
    b=results['boundary']['rows'];n=results['new_source']['rows']
    assert len(b)==4 and len(n)==36 and len(conflicts)==2
    assert all(r['available']['v7_4']==r['available']['v7_5_1'] for r in b+n)
    metrics=results['new_source']['summary']['versions']['v7_5_1']
    assert metrics['visible_hidden']==10 and metrics['occluded_shown']==1
    results.update(status='EVALUATED_WITH_BOUNDARY_LABEL_CONFLICTS',evaluated_utc=now(),conflicts=conflicts,
        comparison='V7.4 and V7.5.1 frozen outputs; no retuning',prior_142_reference_snapshot_updated=False,new_unique_joint_targets=36,repeated_joint_targets=4,
        policy_changed=False,coordinates_changed=False,production_promoted=False,validation_renders=renders,
        limitations=['Latest boundary submission evaluated separately; 78/79 status conflicts not adjudicated or silently overwritten.',
                    '36 new joint-frame labels belong to six frames of two snippets of ONE source; correlated samples, not a population accuracy estimate.',
                    'After inspecting these labels, the source becomes development data if used for tuning; future tuning requires another untouched validation source.',
                    'Uncertain labels excluded from correctness counts. Shown-visible means availability agreement, not approved coordinate accuracy.',
                    'Pixel distances are source-image distances to this reviewer click, not calibrated anatomical ground truth; hidden coordinates are diagnostic only.',
                    'Sparse labels cannot establish exact occlusion onset/recovery timing. Reviewer identity/qualification self-reported, not externally certified.'])
    write(out/'evaluation.json',results)
    boundary_table=''.join(f'<tr><td>{r["index"]}</td><td>{STATUS[r["prior_human_status"]]}</td><td>{STATUS[r["human_status"]]}</td><td>{"显示" if r["available"]["v7_5_1"] else "隐藏"}</td><td>{"新旧冲突，待确认" if r["status_conflict"] else "一致"}</td></tr>' for r in b)
    issues=[r for r in n if r['outcome']['v7_5_1'] in ('visible_hidden','occluded_shown')]
    issue_table=''.join(f'<tr><td>{"背身" if "rear" in r["clip_id"] else "正面"}</td><td>{r["index"]}</td><td>{r["joint_name"]}</td><td>{STATUS[r["human_status"]]}</td><td>{"显示" if r["available"]["v7_5_1"] else "隐藏"}</td><td>{format(r["coordinate_error_px"],".1f") if r["coordinate_error_px"] is not None else "—"}</td><td>{html.escape(", ".join(r["reasons"]["v7_5_1"])) or "门控放行，无拦截原因"}</td></tr>' for r in issues)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.5.1 人工标注对比</title>
<style>body{{max-width:1250px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#25353d;background:#f4f5f5}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #bac7cc;padding:8px;text-align:left}}video,img{{width:100%;max-width:1200px}}figure{{margin:22px 0}}.note{{background:white;padding:18px;border-left:4px solid #b57b40}}a{{color:#175c78}}</style>
<h1>人工复核结果：新增样本仍有过度隐藏和遮挡误显示</h1><p class="note">两份标注通过包身份、源视频、图片、完整性及人工确认字段检查。V7.4 与 V7.5.1 在本次 40 个提交点上显隐结果相同。新来源 36 点：28 可见、6 遮挡、2 不确定；可见却隐藏 10/28，遮挡却显示 1/6。暂不接入默认工作台。</p>
<h2>旧视频左肩 76–79 帧：新旧标注冲突</h2><table><tr><th>帧</th><th>此前标注</th><th>本次标注</th><th>两版输出</th><th>状态</th></tr>{boundary_table}</table>
<p>按本次提交单独评估，76 帧显示一致，77–79 帧均为可见却隐藏。但 78、79 帧从此前“遮挡”变为本次“可见”，需确认是否正式修订旧标签。没有覆盖已有 142 点参考集，也没有把这 4 个重复点当作新增独立样本。此前“78–79 隐藏正确”的结论仅适用于旧标签，不能继续作为无争议结论。</p>
<h2>新来源：两版均为 10 个可见却隐藏、1 个遮挡却显示</h2><p>18 个可见点显示，5 个遮挡点隐藏；2 个不确定点中，正面第 10 帧右肩隐藏，第 75 帧左腕显示，均不判对错。显隐一致不代表定位准确，下面距离仅为原图像素中模型坐标到本次点击的距离。</p>
<table><tr><th>片段</th><th>帧</th><th>关节</th><th>人工</th><th>模型</th><th>点击距离 px</th><th>触发原因</th></tr>{issue_table}</table>
<h2>修正方向</h2><p>优先检查正面第 75 帧左肘的遮挡误显示。它在此前若干帧持续显示，现有稀疏标注不足以判断是隐藏太晚还是曾经恢复过早，不能直接把它称为恢复过早。</p>
<p>随后处理有图像证据支持的误隐藏：背身第 35 帧右肩、右肘、右腕；正面第 10、75 帧右肘。背身第 10、60 帧右肩仍被标为遮挡，因此不能把整段右肩全部放开。正面第 75 帧右腕处于恢复确认阶段，可针对确认逻辑检查。</p>
<p>背身第 60 帧右肘、右腕虽然标为可见，但隐藏坐标距点击约 31.0、38.9 px；需同时改善定位或验证图像候选，单纯显示原点不保证改善。所有距离均未经过人体尺寸或人工误差校准，不作为统一放行阈值。</p>
<p>本轮没有改规则或坐标。新样本仅一个视频来源、6 个复核帧，不能外推整段误差率或完整恢复边界。如果下一轮据此调参，应将其归入开发集，并用另一未见来源做验证。复核者信息来自导出文件，未认证专业资质。</p>
{''.join(sections)}<p><a href="evaluation.json">完整逐点评估与冲突记录</a> · <a href="boundary-human-reviewed.json">原样保存的旧边界提交</a> · <a href="new_source-human-reviewed.json">原样保存的新来源提交</a> · <a href="manifest.json">输入校验记录</a></p></html>'''
    (out/'index.html').write_text(page,encoding='utf-8')
    for p,h in inputs.items():assert digest(Path(p))==h,p
    verify_new();write(out/'manifest.json',dict(created_utc=now(),inputs_sha256=inputs,prior_reference_preserved=True,reviewer_qualification_not_verified=True))
    write(out/'receipt.json',dict(status='COMPLETE_PENDING_BOUNDARY_ADJUDICATION',assets={p.relative_to(out).as_posix():digest(p) for p in out.rglob('*') if p.is_file()}))
    print(out.as_posix());print(results['new_source']['summary']);print('Conflicts:',conflicts)


if __name__=='__main__':main()
