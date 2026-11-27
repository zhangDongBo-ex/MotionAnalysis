"""Audit blind packets and export the frozen new-source experiment, without labels."""
from pathlib import Path
import sys, re, subprocess, zipfile, json, html
from copy import deepcopy
from html.parser import HTMLParser
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from scripts.run_independent_validation import read,write,digest,now
from scripts.validate_joint_new_source_v7_5_1 import OUT,verify


def packets():
    from scripts.independent_review import validate_labels as full
    from scripts.build_v7_2_target_review import validate_labels as target
    checks=[]
    for folder,archive,validator,n in [
        (ROOT/'data/qa/joint-availability-v7-5-1/boundary-human-review-4',ROOT/'data/qa/joint-availability-v7-5-1/boundary-human-review-4.zip',target,4),
        (OUT/'human-review',OUT/'human-review-6.zip',full,36)]:
        t=read(folder/'labels-template.json');assert sum(len(f['joints']) for f in t['frames'])==n
        assert all(j==dict(status='unreviewed',xy=None,uncertainty_px=None) for f in t['frames'] for j in f['joints'].values())
        try:validator(t,t)
        except ValueError:pass
        else:raise AssertionError('Draft accepted as human review')
        # Validator smoke fixture exists only in memory; never becomes an annotation artifact.
        fixture=deepcopy(t);fixture.update(status='HUMAN_REVIEWED',human_attestation=True)
        fixture['reviewer'].update(name='IN_MEMORY_SCHEMA_TEST',reviewed_at=now())
        for f in fixture['frames']:
            for j in f['joints'].values():j['status']='uncertain'
        validator(fixture,t)
        for f in t['frames']:assert digest(folder/f['image'])==f['image_sha256']
        page=(folder/'index.html').read_text(encoding='utf-8')
        scripts=re.findall(r'<script[^>]*>(.*?)</script>',page,re.S)
        assert scripts and '__PACKET_DATA__' not in page
        for script in scripts:subprocess.run(['node','--check'],input=script,encoding='utf-8',check=True,capture_output=True)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            for p in folder.rglob('*'):
                if p.is_file():assert z.read(folder.name+'/'+p.relative_to(folder).as_posix())==p.read_bytes()
        checks.append(dict(packet_id=t['packet_id'],frames=len(t['frames']),joints=n,blank=True,draft_rejected=True,js_syntax='PASS',zip_exact=True,zip_sha256=digest(archive)))
    write(OUT/'packet-validation.json',dict(status='PASS',checked_utc=now(),checks=checks,ui_runtime_tested=False))
    print(json.dumps(checks),flush=True)


def export():
    from scripts.export_joint_availability_v7_5_1 import render
    data=verify();run=read(OUT/'run.json');assert run['status']=='COMPLETED_PENDING_HUMAN_REVIEW'
    for p,h in read(OUT/'run-receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    receipt=read(OUT/'registration-receipt.json');assert digest(OUT/'dataset.json')==receipt['dataset_sha256']
    assert digest(OUT/'human-review/receipt.json')==receipt['packet_receipt_sha256']
    for p,h in read(OUT/'human-review/receipt.json')['assets'].items():assert digest(OUT/'human-review'/p)==h
    prior_validation={}
    if (OUT/'export-receipt.json').exists():
        prior=read(OUT/'export-receipt.json')
        for group in ['assets','preview_assets']:
            for p,h in prior[group].items():assert digest(OUT/p)==h,p
        prior_validation={v['id']:v for v in read(OUT/'export-validation.json')['clips']}
    validation=[];sections=[];table=[];hidden_diagnostics=[]
    for s,r in zip(data['clips'],run['clips']):
        assert s['id']==r['id'] and digest(ROOT/s['input_path'])==s['source_input_sha256']
        cid=s['id'];folder=OUT/'results'/cid;frames=read(folder/'frames.json')['frames'];base=read(folder/'coordinate-base-v5.json')['frames']
        assert len(frames)==s['frame_count'] and [f['t'] for f in frames]==s['times']
        assert all(f['landmarks']==b['landmarks'] for f,b in zip(frames,base))
        # Check that the runner's clipping order gives the exact historical upper crop on this dataset.
        upper=read(folder/'upper.json')['frames'];crop_differences=[]
        for i,(b,o) in enumerate(zip(base,upper)):
            p=np.asarray(b['landmarks'],float)
            if p.shape!=(33,4):continue
            xy=p[:25,:2]*[s['video']['width'],s['video']['height']];valid=(p[:25,3]>=.6)&np.isfinite(xy).all(axis=1)
            if valid.sum()<8:continue
            lo=xy[valid].min(axis=0);hi=xy[valid].max(axis=0);margin=(hi-lo)*.15
            box=np.r_[np.maximum(lo-margin,[0,0]),np.minimum(hi+margin,[s['video']['width'],s['video']['height']])]
            if o.get('bbox') is not None and not np.allclose(box,o['bbox'],atol=1e-8,rtol=0):crop_differences.append(i)
        indices=set(s['fixed_review_frames'])
        for i in range(1,len(frames)):
            if any(frames[i][field][str(j)]['review_available']!=frames[i-1][field][str(j)]['review_available'] for field in ['joint_review_v7_4','joint_review_v7_5_1'] for j in range(11,17)):
                indices.update(range(max(0,i-1),min(len(frames),i+2)))
        v=prior_validation.get(cid) or render(s,frames,{},OUT/'preview'/cid,indices)
        assert v['decoded_frames']==len(frames) and v['selected_frames']==sorted(indices)
        validation.append({**v,'id':cid,'coordinates_unchanged':True,'upper_crop_historical_difference_frames':crop_differences})
        for j,jr in r['joints'].items():
            a,b=jr['v7_4'],jr['v7_5_1'];table.append(f'<tr><td>{html.escape(s["title"])}</td><td>{j}</td><td>{a["shown"]} → {b["shown"]}</td><td>{a["transitions"]} → {b["transitions"]}</td><td>{a["short_runs"]} → {b["short_runs"]}</td></tr>')
            if b['shown']==0:
                from collections import Counter
                hidden_diagnostics.append(dict(clip_id=cid,joint=int(j),hidden_frames=len(frames),reason_counts=dict(Counter(reason for f in frames for reason in f['joint_review_v7_5_1'][j]['reasons'])),human_verdict=None))
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>片段第 {i} 帧</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><p>源视频 {s["source_start"]:.2f}–{s["source_start"]+s["times"][-1]:.2f} 秒；{len(frames)} 帧。</p><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图（尚无人工标注）；中：V7.4；右：V7.5.1。</p><details><summary>固定复核帧及显隐边界</summary>{cards}</details>')
    changes=sum(len(r['changes']) for r in run['clips']);transitions={v:sum(j[v]['transitions'] for r in run['clips'] for j in r['joints'].values()) for v in ['v7_4','v7_5_1']};short={v:sum(j[v]['short_runs'] for r in run['clips'] for j in r['joints'].values()) for v in ['v7_4','v7_5_1']}
    conclusion=('本次两个片段未出现 V7.5.1 相对 V7.4 的显隐变化，不能据此验证新增肩部放行分支的有效性。' if changes==0 else f'本次出现 {changes} 个关节帧显隐变化；是否改善必须等人工标注，不能用显示数量替代准确率。')
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新来源 · 冻结规则验证</title>
<style>body{{max-width:1250px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f4f5f5;color:#25353d}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bdc8cb;padding:8px;text-align:left}}video,img{{width:100%;max-width:1200px}}figure{{margin:20px 0}}a{{color:#165d78}}.note{{background:white;padding:16px;border-left:4px solid #bb8545}}</style>
<h1>新来源验证：155 帧，人工准确性待确认</h1><p class="note">{conclusion} 本轮规则未调参、未接入默认工作台。</p>
<p>来源：<a href="https://www.youtube.com/watch?v=3O4J5g-bKW4">Fitinspires — Master the Forehand Overhead Clear in 5 MINUTES</a>。发布视频 1920×1080、50 fps；两个片段属于同一新来源，分别推理，不跨剪辑镜头跟踪。未核实拍摄原始帧率及播放原速，下载分段经过编码，不能当作 60 fps 原始实拍。</p>
<p>原图筛选后、模型推理前已固定 6 帧（36 个双侧肩肘腕点）。背身片段的后续恢复被镜头切换截断，正面片段脚部接近或超出画面边缘；本轮仅检查上肢复盘，不代表完整运动周期或多来源验证。</p>
<h2>需重点确认的问题</h2><p class="note">背身片段的右肩、右肘两版均全程隐藏（70/70 帧），存在过度保守的风险。右肩全程触发远侧肩滞回风险；右肘 69 帧置信度不足，54 帧还未通过肘部遮挡解除条件，这些原因可重叠。这里的隐藏表示复盘暂不展示，不能解释为真实遮挡。新复核包已覆盖这两个关节；尚无人工结论，未为这段视频放宽阈值。</p>
<h2>自动检查</h2><p>V7.4 → V7.5.1：显隐切换 {transitions['v7_4']} → {transitions['v7_5_1']}；按现有过滤器定义的短展示段 {short['v7_4']} → {short['v7_5_1']}。两版所有肘腕输出相同，关节坐标未修改。这些是稳定性和一致性检查，不是遮挡识别准确率。</p>
<table><tr><th>片段</th><th>关节编号</th><th>显示帧数</th><th>显隐切换</th><th>短展示段</th></tr>{''.join(table)}</table><p>11/12：左/右肩；13/14：左/右肘；15/16：左/右腕，均按运动员自身左右。</p>
<h2>下一步人工复核</h2><p>先完成<a href="../joint-availability-v7-5-1/boundary-human-review-4/index.html">旧视频 76–79 帧左肩复核</a>，再完成<a href="human-review/index.html">新来源 6 帧复核</a>。两包均无模型答案。看不清选“不确定”，明确被挡住选“遮挡”，能可靠定位才点击关节中心。旧标签冲突将单独列出，不直接覆盖。</p>
{''.join(sections)}<p><a href="run.json">运行结果</a> · <a href="dataset.json">推理前登记</a> · <a href="packet-validation.json">复核包检查</a> · <a href="export-validation.json">完整视频导出检查</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href') and v and not v.startswith(('https:','#')):assert (OUT/v).is_file(),v
    write(OUT/'export-validation.json',dict(status='PASS',checked_utc=now(),clips=validation,changed_joint_frames=changes,transitions=transitions,short_shown_runs=short,fully_hidden_joint_diagnostics=hidden_diagnostics,human_accuracy=None,production_promoted=False))
    Links().feed(page);verify()
    write(OUT/'export-receipt.json',dict(assets={p.relative_to(OUT).as_posix():digest(p) for p in [OUT/'index.html',OUT/'export-validation.json',OUT/'packet-validation.json',Path(__file__)] if p.is_relative_to(OUT)},preview_assets={p.relative_to(OUT).as_posix():digest(p) for p in (OUT/'preview').rglob('*') if p.is_file()},exporter_sha256=digest(Path(__file__))))
    print(json.dumps(read(OUT/'export-validation.json')),flush=True)


if __name__=='__main__':packets() if len(sys.argv)>1 and sys.argv[1]=='packets' else export()
