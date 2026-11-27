"""Evaluate the returned 25-point review without changing the frozen candidate."""
from pathlib import Path
from copy import deepcopy
from collections import Counter
from html.parser import HTMLParser
import sys,math,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.build_v7_2_target_review import validate_labels
from scripts.run_joint_availability_v7_6_1 import OUT,BASE,FIELDS,metrics
from scripts.render_joint_policy_comparison import render


def main():
    source=Path('D:/SoftWares/ChromeDownloads/joint-availability-v7-6-1-right-elbow-25-human-reviewed.json');packet=OUT/'right-elbow-human-review-25'
    labels=validate_labels(read(source),read(packet/'labels-template.json'))
    for name in ['receipt.json','export-receipt.json']:
        for p,h in read(OUT/name)['assets'].items():assert digest(OUT/p)==h,p
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    pointer=read(BASE/'current-human-reference.json');prior_path=ROOT/pointer['snapshot'];assert digest(prior_path)==pointer['snapshot_sha256']
    prior=read(prior_path);assert len(prior['rows'])==187 and not prior['unresolved_conflicts']
    rows=deepcopy(prior['rows']);previous_keys={(r['clip_id'],r['index'],r['joint']) for r in rows}
    dest=OUT/('right-elbow-human-evaluation-'+digest(source)[:12]);dest.mkdir(exist_ok=False);shutil.copyfile(source,dest/'human-reviewed.json')
    files=[source,packet/'labels-template.json',prior_path,BASE/'current-human-reference.json',OUT/'manifest.json',OUT/'evaluation.json',Path(__file__)]
    specs={s['id']:s for s in read(OUT/'dataset.json')['clips']};models={}
    for cid,s in specs.items():
        p=OUT/cid/'frames.json';files.extend([p,ROOT/s['path']]);assert digest(ROOT/s['path'])==s['sha256'];models[cid]=read(p)['frames']
    new_rows=[]
    for f in labels['frames']:
        cid=f['clip_id'];i=f['frame_index'];j=int(f['target_joint']);s=specs[cid];assert (cid,i,j) not in previous_keys
        assert digest(packet/f['image'])==f['image_sha256'] and f['source_sha256']==s['sha256']
        model=models[cid][i];assert abs(model['t']-f['t'])<1e-6
        h=f['joints'][str(j)];xy=[model['landmarks'][j][0]*s['video']['width'],model['landmarks'][j][1]*s['video']['height']] if model['landmarks'] is not None else None
        new_rows.append(dict(clip_id=cid,index=i,t=f['t'],joint=j,joint_name='右肘',human_status=h['status'],human_xy=h['xy'],human_uncertainty_px=h['uncertainty_px'],
            model_xy=xy,coordinate_error_px=math.dist(xy,h['xy']) if xy is not None and h['status']=='visible' else None,
            label_source_sha256=digest(source),label_provenance=source.name,reviewer=labels['reviewer']))
    rows+=new_rows
    for r in rows:
        f=models[r['clip_id']][r['index']];j=str(r['joint']);r.pop('outcome',None)
        r['available']={v:f[field][j]['review_available'] for v,field in FIELDS.items()};r['reasons']={v:f[field][j]['reasons'] for v,field in FIELDS.items()}
        known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
        r['gain']=known and r['available']['v7_6']!=target and r['available']['v7_6_1']==target
        r['regression']=known and r['available']['v7_6']==target and r['available']['v7_6_1']!=target
    keys={(r['clip_id'],r['index'],r['joint']) for r in rows};assert len(rows)==len(keys)==212
    frozen=read(OUT/'evaluation.json');changed={(c['clip_id'],c['index'],c['joint']) for c in frozen['changes']}
    assert len(changed)==23 and changed<=keys
    remaining=[r for r in new_rows if r['human_status']=='visible' and not r['available']['v7_6_1']]
    diagnostics=[]
    for r in remaining:
        p=BASE/'foreground'/r['clip_id']/'frames.json';files.append(p);proposal=read(p)['frames'][r['index']]['joint_availability_v7_6']['14']
        diagnostics.append(dict(clip_id=r['clip_id'],index=r['index'],joint=14,proposal_state=proposal['state'],proposal_reasons=proposal['reasons'],checks=proposal['checks'],
            explanation='Foreground image peak falls below the existing 3.75 admission threshold.' if r['clip_id']=='botong-clear-occlusion' else 'Foreground evidence passes, but ordinary recovery confirmation has not yet completed.'))
    report=dict(status='ADDED_DISPLAY_POINTS_CONFIRMED_BOUNDARY_FALSE_HIDES_REMAIN',evaluated_utc=now(),reviewer=labels['reviewer'],human_review_sha256=digest(source),
        new_unique_targets=25,repeated_targets=0,total_unique_targets=212,new_submission_human_counts=dict(Counter(r['human_status'] for r in new_rows)),new_submission_summary=metrics(new_rows),
        new_submission_gains=sum(r['gain'] for r in new_rows),new_submission_regressions=sum(r['regression'] for r in new_rows),
        combined_summary=metrics(rows),by_subset={n:metrics([r for r in rows if r['clip_id'].startswith('fitinspires')==b]) for n,b in [('old151',False),('new61',True)]},
        combined_human_counts=dict(Counter(r['human_status'] for r in rows)),combined_gains=sum(r['gain'] for r in rows),combined_regressions=sum(r['regression'] for r in rows),
        all_changed_points_now_labelled=True,remaining_boundary_false_hides=remaining,boundary_diagnostics=diagnostics,rows=rows,unresolved_conflicts=[],
        transitions=frozen['transitions'],short_display_runs=frozen['short_display_runs'],confirmed_left_elbow_boundary_retained=True,policy_changed=False,coordinates_changed=False,production_promoted=False,
        limits=['Targeted review around known changes; not independent generalization validation.',
                'No right-elbow occluded labels in this submitted batch, so this batch cannot estimate occlusion sensitivity.',
                'Frame 68 remains hidden despite visible annotation; earlier frames unreviewed. Frame 130 remains hidden despite visible annotation; frame 131 unreviewed.',
                'The new front clip ends at 84; subsequent recovery exit is unavailable.',
                'Visibility agreement does not certify exact coordinates. Pixel distances are against self-reported reviewer clicks, not calibrated anatomy.'])
    assert report['new_submission_gains']==22 and report['combined_gains']==23 and report['combined_regressions']==0
    assert report['new_submission_human_counts']=={'visible':25}
    assert {(r['clip_id'],r['index']) for r in remaining}=={('botong-clear-occlusion',130),('fitinspires-front-follow',68)}
    assert report['combined_human_counts']=={'visible':121,'occluded':73,'uncertain':18}
    hashes={p.resolve().as_posix():digest(p) for p in files};write(dest/'evaluation.json',report)
    write(dest/'reference-snapshot.json',dict(status='REVIEWED',created_utc=now(),rows=rows,total_unique_targets=212,prior_snapshot_sha256=digest(prior_path),
        prior_snapshot=prior_path.relative_to(ROOT).as_posix(),new_review_sha256=digest(source),unresolved_conflicts=[],scope='Old151 and new61 strata; targeted human confirmation, not held-out accuracy.'))
    videos=[];sections=[]
    for cid in dict.fromkeys(f['clip_id'] for f in labels['frames']):
        drawing={}
        for r in rows:
            if r['clip_id']==cid:drawing.setdefault(r['index'],[]).append(r)
        indices={f['frame_index'] for f in labels['frames'] if f['clip_id']==cid}
        if cid=='fitinspires-front-follow':indices.add(75)
        videos.append(dict(id=cid,**render(specs[cid],models[cid],drawing,dest/'preview'/cid,indices,list(FIELDS.values()),['V7.6 guard','V7.6.1 / human-reviewed'])))
        table=''.join(f'<tr><td>{r["index"]}</td><td>可见</td><td>{"显示" if r["available"]["v7_6"] else "隐藏"}</td><td>{"显示" if r["available"]["v7_6_1"] else "隐藏"}</td><td>{"确认改善" if r["gain"] else "仍误隐藏" if not r["available"]["v7_6_1"] else "两版一致"}</td></tr>' for r in rows if r['clip_id']==cid and r['joint']==14 and r['index'] in indices)
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{specs[cid]["title"]}</h2><table><tr><th>帧</th><th>人工</th><th>V7.6</th><th>V7.6.1</th><th>结论</th></tr>{table}</table><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><details><summary>展开逐帧对照</summary>{cards}</details>')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.6.1 右肘人工复核结果</title>
<style>body{{max-width:1250px;margin:28px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f4f5f5;color:#25343c}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bcc7cb;padding:9px;text-align:left}}video,img{{width:100%;max-width:1200px}}figure{{margin:22px 0}}.note{{background:white;padding:18px;border-left:4px solid #39866e}}a{{color:#176680}}</style>
<h1>新增右肘显示点全部得到人工可见标注支持</h1><p class="note">25 个提交点全部标为可见。此前待确认的 22 个新增显示点均与标注一致，没有发现恢复过早；加上此前新正面第 75 帧，共确认 V7.6.1 相对 V7.6 的 23 个改善、0 个标注点退化。</p>
<p>旧男教练 123–129 帧的延长显示、新正面 69–84 帧的恢复显示均有了人工参考；原有左肘遮挡修正保留。旧片第 122 帧两版均显示正确。有效参考集从 187 增至 212 个唯一关节点帧，没有重复计数或标注冲突。</p>
<h2>仍有两个边界点误隐藏</h2><table><tr><th>位置</th><th>人工</th><th>两版输出</th><th>诊断</th></tr><tr><td>旧男教练右肘，第 130 帧</td><td>可见</td><td>隐藏</td><td>五视图最低分约 3.626，低于当前 3.75 阈值，前景放行失败，重新被躯干投影风险拦截。</td></tr><tr><td>新正面右肘，第 68 帧</td><td>可见</td><td>隐藏</td><td>当帧前景证据已通过，但恢复确认时间尚未完成，直到 69 帧才显示。</td></tr></table>
<p>这两点属于已有误隐藏，不是本轮新增退化。第 130 帧表明旧片隐藏开始得偏早；第 68 帧表明新片至少还有一个可见帧未及时恢复。不能据此推断未标注的第 131 帧或第 67 帧状态。单帧分数不应直接当作遮挡概率，下一轮需结合连续证据检查边界，不能仅为匹配这两帧全局下调阈值。</p>
<h2>重新统计（可见却隐藏 / 遮挡却显示）</h2><table><tr><th>参考集</th><th>V7.6</th><th>V7.6.1</th></tr><tr><td>旧两段视频 151 点</td><td>18 / 3</td><td>11 / 3</td></tr><tr><td>新来源 61 点</td><td>26 / 0</td><td>10 / 0</td></tr></table>
<p>212 点共 121 可见、73 遮挡、18 不确定；不确定点不判对错。模型规则和坐标没有修改，全片显隐切换仍为 75 → 76、短展示段为 0。多出的恢复段现在具有人工可见标注支持，但新片结束后的退出过程仍无视频可验证。</p>
{''.join(sections)}<p>左：原图与人工参考；中：V7.6；右：V7.6.1。本次是围绕候选改动的定向复核，并非独立泛化测试；提交批次没有遮挡点，不能单独估计遮挡识别能力。默认工作台尚未接入。</p>
<p><a href="evaluation.json">完整评估与边界诊断</a> · <a href="reference-snapshot.json">212 点有效参考集</a> · <a href="human-reviewed.json">原样保存的提交</a> · <a href="../index.html">原始候选报告</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href') and v and not v.startswith(('https:','#')):assert (dest/v).is_file(),v
    Links().feed(page)
    for p,h in hashes.items():assert digest(Path(p))==h,p
    write(dest/'validation.json',dict(status='PASS',checked_utc=now(),input_sha256=hashes,videos=videos,packet_identity_valid=True,new_unique_targets=25,all_added_display_points_labelled=True,model_rerun_required=False,production_promoted=False))
    write(dest/'receipt.json',dict(assets={p.relative_to(dest).as_posix():digest(p) for p in dest.rglob('*') if p.is_file()}))
    active=OUT/'current-human-reference.json';assert not active.exists()
    write(active,dict(status=report['status'],snapshot=(dest/'reference-snapshot.json').relative_to(ROOT).as_posix(),snapshot_sha256=digest(dest/'reference-snapshot.json'),
        evaluation=(dest/'evaluation.json').relative_to(ROOT).as_posix(),report=(dest/'index.html').relative_to(ROOT).as_posix(),prior_reference_pointer=(BASE/'current-human-reference.json').relative_to(ROOT).as_posix(),
        unresolved_conflicts=[],total_unique_targets=212,note='Latest reference for subsequent experiments. Preserve prior snapshots; 130/68 right-elbow false hides remain.'))
    print(dest/'index.html');print('PASS: 25 new labels, 212 unique targets, 22 additional / 23 total gains, zero labelled regressions; two boundary false hides remain.')


if __name__=='__main__':main()
