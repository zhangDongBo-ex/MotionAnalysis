"""Import the returned nine-point review; retain frozen predictions and prior reports."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from html.parser import HTMLParser
import sys,math,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.build_v7_2_target_review import validate_labels
from scripts.run_joint_availability_v7_6 import OUT,OLD,score
from scripts.export_joint_availability_v7_6 import render


def main():
    source=Path('D:/SoftWares/ChromeDownloads/joint-availability-v7-6-left-elbow-boundary-9-human-reviewed.json')
    packet=OUT/'left-elbow-boundary-human-review-9'
    labels=validate_labels(read(source),read(packet/'labels-template.json'))
    for filename in ['receipt.json','export-receipt.json']:
        for rel,h in read(OUT/filename)['assets'].items():assert digest(OUT/rel)==h,rel
    for rel,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/rel)==h,rel
    pointer=read(OLD/'current-human-reference.json');prior_path=ROOT/pointer['snapshot'];assert digest(prior_path)==pointer['snapshot_sha256']
    prior=read(prior_path);old_rows=deepcopy(prior['rows']);assert len(old_rows)==178 and not prior['unresolved_conflicts']
    previous_keys={(r['clip_id'],r['index'],r['joint']) for r in old_rows}
    dest=OUT/('boundary-human-evaluation-'+digest(source)[:12]);dest.mkdir(exist_ok=False)
    shutil.copyfile(source,dest/'human-reviewed.json')
    specs={s['id']:s for s in read(OUT/'dataset.json')['clips']};models={}
    files=[source,packet/'labels-template.json',prior_path,OLD/'current-human-reference.json',OUT/'manifest.json',OUT/'evaluation.json',OUT/'final-validation.json',Path(__file__)]
    for cid,s in specs.items():
        p=OUT/'guard'/cid/'frames.json';files.extend([p,ROOT/s['path']]);assert digest(ROOT/s['path'])==s['sha256'];models[cid]=read(p)['frames']
    new_rows=[]
    for f in labels['frames']:
        cid=f['clip_id'];i=f['frame_index'];j=int(f['target_joint']);s=specs[cid];key=(cid,i,j)
        assert key not in previous_keys
        assert f['source_sha256']==s['sha256'] and digest(packet/f['image'])==f['image_sha256']
        model=models[cid][i];assert abs(model['t']-f['t'])<1e-6
        h=f['joints'][str(j)];xy=[model['landmarks'][j][0]*s['video']['width'],model['landmarks'][j][1]*s['video']['height']] if model['landmarks'] is not None else None
        new_rows.append(dict(clip_id=cid,index=i,t=f['t'],joint=j,joint_name='左肘',human_status=h['status'],human_xy=h['xy'],human_uncertainty_px=h['uncertainty_px'],
            model_xy=xy,coordinate_error_px=math.dist(xy,h['xy']) if h['status']=='visible' and xy is not None else None,
            label_source_sha256=digest(source),label_provenance='joint-availability-v7-6-left-elbow-boundary-9-human-reviewed.json',reviewer=labels['reviewer']))
    rows=old_rows+new_rows
    for r in rows:
        f=models[r['clip_id']][r['index']];j=str(r['joint']);r.pop('outcome',None)
        r['available']={v:f['joint_review_'+v][j]['review_available'] for v in ['v7_5_1','v7_6']}
        r['reasons']={v:f['joint_review_'+v][j]['reasons'] for v in ['v7_5_1','v7_6']}
        known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
        r['gain']=known and r['available']['v7_5_1']!=target and r['available']['v7_6']==target
        r['regression']=known and r['available']['v7_5_1']==target and r['available']['v7_6']!=target
    assert len(rows)==187 and len({(r['clip_id'],r['index'],r['joint']) for r in rows})==187
    cid='fitinspires-front-follow';window=sorted([r for r in rows if r['clip_id']==cid and r['joint']==13 and 70<=r['index']<=79],key=lambda r:r['index'])
    assert [r['index'] for r in window]==list(range(70,80))
    window_errors=[r['index'] for r in window if r['human_status'] in ('visible','occluded') and r['available']['v7_6']!=(r['human_status']=='visible')]
    prior_experiment=read(OUT/'guard/evaluation.json')
    report=dict(status='REVIEWED_BOUNDARY_CONFIRMED',evaluated_utc=now(),reviewer=labels['reviewer'],human_review_sha256=digest(source),
        new_unique_targets=9,repeated_targets=0,total_unique_targets=187,new_submission_summary=score(new_rows),new_submission_human_counts=dict(Counter(r['human_status'] for r in new_rows)),
        new_submission_gains=sum(r['gain'] for r in new_rows),new_submission_regressions=sum(r['regression'] for r in new_rows),
        combined_summary=score(rows),by_subset={name:score([r for r in rows if r['clip_id'].startswith('fitinspires')==is_new]) for name,is_new in [('old142',False),('new45',True)]},
        combined_human_counts=dict(Counter(r['human_status'] for r in rows)),combined_gains=sum(r['gain'] for r in rows),combined_regressions=sum(r['regression'] for r in rows),
        boundary_window=window,boundary_errors=window_errors,rows=rows,unresolved_conflicts=[],
        transitions=prior_experiment['transitions'],short_display_runs=prior_experiment['short_display_runs'],policy_changed=False,coordinates_changed=False,production_promoted=False,
        limits=['Visibility agreement on frames 70-79 does not establish later recovery or sub-frame occlusion timing.',
                'New labels were selected around this candidate change; they are targeted confirmation, not independent generalization evidence.',
                'Four clips from three source videos; correlated joint-frame references, not independent statistical samples.',
                'Uncertain points excluded from correctness. Reviewer information self-reported, not independently certified.'])
    assert report['new_submission_gains']==7 and report['combined_gains']==8 and report['combined_regressions']==0 and not window_errors
    assert report['combined_summary']['v7_6']['visible_hidden']==20 and report['combined_summary']['v7_6']['occluded_shown']==3
    assert report['combined_summary']['v7_5_1']['occluded_shown']==11
    hashes={p.resolve().as_posix():digest(p) for p in files}
    write(dest/'evaluation.json',report)
    write(dest/'reference-snapshot.json',dict(status='REVIEWED',created_utc=now(),rows=rows,total_unique_targets=187,prior_snapshot_sha256=digest(prior_path),
        prior_snapshot=prior_path.relative_to(ROOT).as_posix(),new_review_sha256=digest(source),unresolved_conflicts=[],prior_adjudication_history=prior['history'],scope='Use separate old142/new45 metrics; targeted confirmation not independent validation.'))
    drawing={}
    for r in rows:
        if r['clip_id']==cid:drawing.setdefault(r['index'],[]).append(r)
    video=render(specs[cid],models[cid],drawing,dest/'preview',set(range(70,80)),'V7.6 guard / reviewed boundary')
    table=''.join(f'<tr><td>{r["index"]}</td><td>{"可见" if r["human_status"]=="visible" else "遮挡"}</td><td>{"显示" if r["available"]["v7_5_1"] else "隐藏"}</td><td>{"显示" if r["available"]["v7_6"] else "隐藏"}</td><td>{"本次新增" if r["index"]!=75 else "此前已标注"}</td></tr>' for r in window)
    cards=''.join(f'<figure><img loading="lazy" src="preview/frame-{i:03d}.jpg"><figcaption>第 {i} 帧</figcaption></figure>' for i in range(70,80))
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.6 左肘边界人工复核结果</title>
<style>body{{max-width:1250px;margin:28px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f4f5f5;color:#25343c}}th,td{{border:1px solid #bac5ca;padding:9px;text-align:left}}table{{border-collapse:collapse;width:100%}}img,video{{width:100%;max-width:1200px}}figure{{margin:24px 0}}.note{{padding:18px;background:white;border-left:4px solid #33826b}}a{{color:#176680}}</style>
<h1>左肘进入边界通过本次人工复核</h1><p class="note">9 帧提交有效：第 70 帧可见，第 71–74、76–79 帧遮挡；结合此前第 75 帧遮挡标注，70–79 帧已逐帧覆盖。V7.6 在这个窗口的显隐判断全部与人工标注一致，没有发现过早隐藏。</p>
<table><tr><th>帧</th><th>人工状态</th><th>V7.5.1</th><th>V7.6 guard</th><th>标注来源</th></tr>{table}</table>
<p>本次新增确认 7 个改善，未发现退化；加上此前第 75 帧，共 8 个确认改善。第 79 帧原版已隐藏，两版均一致。9 点均为新目标，无重复计数、无新旧冲突，有效参考集由 178 增至 187 点。</p>
<h2>更新后的对比</h2><table><tr><th>参考集</th><th>V7.5.1：可见却隐藏 / 遮挡却显示</th><th>V7.6 guard：可见却隐藏 / 遮挡却显示</th></tr><tr><td>旧两段视频 142 点</td><td>10 / 3</td><td>10 / 3</td></tr><tr><td>新来源 45 点（原 36 + 本次 9）</td><td>10 / 8</td><td>10 / 0</td></tr></table>
<p>187 点共 96 可见、73 遮挡、18 不确定；不确定点不判对错。规则没有调整，沿用冻结的全片检查：527 帧显隐切换 75 → 75，短展示段为 0；原始坐标、肩部和腕部结果不变。此前报告的“相邻帧待复核”由本报告更新，历史文件保留。</p>
<h2>完整片段及新标注</h2><video controls preload="metadata" src="preview/comparison.mp4"></video><p>左：原图与人工参考；中：V7.5.1；右：V7.6 guard。完整 85 帧，50 fps。</p><details><summary>展开 70–79 帧对照</summary>{cards}</details>
<h2>后续重点</h2><p>这段左肘进入边界无需重复标注，可以保留为离线候选。下一步可转向右肘误隐藏，例如正面第 75 帧，同时避免此前放宽候选新增的显隐切换。旧视频第 77–79 帧左肩误隐藏也仍待处理。</p>
<p>本次是针对已知改动的边界复核，不是新来源泛化测试；不能据此判断第 79 帧之后的恢复边界。尚未接入默认工作台，接入前仍需未见来源验证。复核者身份与资质未经外部认证。</p>
<p><a href="evaluation.json">完整评估</a> · <a href="reference-snapshot.json">187 点有效参考集</a> · <a href="human-reviewed.json">原样保存的提交</a> · <a href="../index.html">原始实验记录</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ['src','href'] and v and not v.startswith(('https:','#')):assert (dest/v).is_file(),v
    Links().feed(page)
    for p,h in hashes.items():assert digest(Path(p))==h,p
    assert digest(dest/'human-reviewed.json')==digest(source)
    write(dest/'validation.json',dict(status='PASS',checked_utc=now(),input_sha256=hashes,video=video,packet_identity_valid=True,prior_reference_preserved=True,
        all_nine_new_targets=True,all_ten_window_frames_labelled=True,model_rerun_required=False,policy_unchanged=True,production_promoted=False))
    write(dest/'receipt.json',dict(assets={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file()}))
    active=OUT/'current-human-reference.json';assert not active.exists()
    write(active,dict(status='REVIEWED_BOUNDARY_CONFIRMED',snapshot=(dest/'reference-snapshot.json').relative_to(ROOT).as_posix(),snapshot_sha256=digest(dest/'reference-snapshot.json'),
        evaluation=(dest/'evaluation.json').relative_to(ROOT).as_posix(),report=(dest/'index.html').relative_to(ROOT).as_posix(),prior_reference_pointer=(OLD/'current-human-reference.json').relative_to(ROOT).as_posix(),
        unresolved_conflicts=[],total_unique_targets=187,note='Latest effective reference for subsequent experiments. Prior snapshots and candidate records remain frozen.'))
    print(dest/'index.html');print('PASS: 9 new labels, 187 unique targets, 7 additional / 8 total gains, zero labelled regressions.')


if __name__=='__main__':main()
