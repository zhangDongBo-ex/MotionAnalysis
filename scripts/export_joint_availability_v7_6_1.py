"""Export direct foreground recovery comparison and all unlabelled changes for review."""
from pathlib import Path
from copy import deepcopy
from html.parser import HTMLParser
import sys,json,shutil,zipfile,re,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
from scripts.run_independent_validation import read,write,digest,now
from scripts.run_joint_availability_v7_6_1 import OUT,BASE
from scripts.render_joint_policy_comparison import render
from scripts.build_v7_2_target_review import validate_labels


def build_packet(specs,report):
    folder=OUT/'right-elbow-human-review-25';folder.mkdir();(folder/'images').mkdir();(folder/'clips').mkdir()
    known={(r['clip_id'],r['index'],r['joint']) for r in report['rows']};groups=[];context=[];clips=[];selection=[]
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-6-1-right-elbow-25',dataset_sha256=digest(OUT/'dataset.json'),
        status='DRAFT',human_attestation=False,reviewer_profile_required=True,reviewer=dict(name='',kind='general',qualification='',qualification_verified=False,reviewed_at=''),frames=[])
    for spec in specs:
        cid=spec['id'];changed={r['index'] for r in report['changes'] if r['clip_id']==cid and r['joint']==14}
        if not changed:continue
        possible=changed|{min(changed)-1,max(changed)+1};targets=sorted(i for i in possible if 0<=i<len(spec['times']) and (cid,i,14) not in known)
        gid=cid+'-right-elbow';groups.append(dict(id=gid,clip_id=cid,joint='14',start=min(targets),end=max(targets),title=spec['title']+' · 右肘'))
        selection.append(dict(clip_id=cid,changed_frames=sorted(changed),targets=targets,before_boundary=min(changed)-1,after_boundary=max(changed)+1 if max(changed)+1<len(spec['times']) else None,
            after_boundary_missing_due_to_clip_end=max(changed)+1==len(spec['times'])))
        context_ids=set(range(max(0,min(targets)-2),min(len(spec['times']),max(targets)+3)))
        cap=cv2.VideoCapture(str(ROOT/spec['path']))
        for i,t in enumerate(spec['times']):
            ok,im=cap.read();assert ok
            if i not in context_ids:continue
            name=f'images/{cid}-{i:04d}.png';assert cv2.imwrite(str(folder/name),im);h=digest(folder/name)
            context.append(dict(clip_id=cid,frame_index=i,t=t,group_id=gid,image=name,image_sha256=h,is_target=i in targets))
            if i in targets:template['frames'].append(dict(key=f'{cid}/{i}/14',clip_id=cid,frame_index=i,t=t,image=name,source_sha256=spec['sha256'],image_sha256=h,width=spec['video']['width'],height=spec['video']['height'],
                target_joint='14',group_id=gid,joints={'14':dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note=''))
        cap.release();video=f'clips/{cid}.mp4';shutil.copyfile(ROOT/spec['path'],folder/video);assert digest(folder/video)==spec['sha256']
        clips.append(dict(id=cid,title=spec['title'],video=video,url=spec['url'],fps=spec['video']['fps'],source_start=spec['source_start'],roi=spec['roi'],conditions='只复核运动员自身右肘中心。仅按当帧原图判断；不要推测模糊或被挡住的关节位置。'))
    assert len(template['frames'])==25
    payload=dict(template=template,groups=groups,clips=clips,context=context,title='25 帧 · 右肘恢复复核',notice='两组共 25 个右肘点。能可靠定位中心就点击；明确被挡住选遮挡；看不清选不确定。原图没有模型或旧标注答案，不要求邻帧状态一致。')
    page=(ROOT/'scripts/target_joint_review_v7_3.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (folder/'index.html').write_text(page,encoding='utf-8');write(folder/'labels-template.json',template);write(folder/'context-frames.json',context)
    (folder/'使用说明.txt').write_text('只复核运动员自身右肘，共 25 个点。\n旧男教练：122–130 帧，共 9 点；新正面片段：68–74、76–84 帧，共 16 点，75 帧已有标注不重复填写。\n能可靠定位才点关节中心，明确遮挡选遮挡，看不清选不确定。填写姓名并勾选本人确认后导出。\n返回文件：joint-availability-v7-6-1-right-elbow-25-human-reviewed.json\n这些帧围绕已知改动选取，属于定向复核，不是独立测试集。新片段在 84 帧结束，不能据此判断后续退出边界。\n',encoding='utf-8')
    for script in re.findall(r'<script[^>]*>(.*?)</script>',page,re.S):subprocess.run(['node','--check'],input=script,encoding='utf-8',capture_output=True,check=True)
    try:validate_labels(template,template)
    except ValueError:pass
    else:raise AssertionError('Draft accepted')
    fixture=deepcopy(template);fixture.update(status='HUMAN_REVIEWED',human_attestation=True);fixture['reviewer'].update(name='IN_MEMORY_SCHEMA_TEST',reviewed_at=now())
    for f in fixture['frames']:f['joints']['14']['status']='uncertain'
    validate_labels(fixture,template)
    write(folder/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',selection=selection,assets={p.relative_to(folder).as_posix():digest(p) for p in folder.rglob('*') if p.is_file()}))
    with zipfile.ZipFile(OUT/'right-elbow-human-review-25.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in folder.rglob('*'):
            if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    with zipfile.ZipFile(OUT/'right-elbow-human-review-25.zip') as z:
        assert z.testzip() is None
        for p in folder.rglob('*'):
            if p.is_file():assert z.read(folder.name+'/'+p.relative_to(folder).as_posix())==p.read_bytes()
    return dict(target_count=25,targets_are_previously_unlabelled=True,selection=selection,draft_rejected=True,js_syntax='PASS',zip_exact=True,ui_runtime_tested=False)


def main():
    for rel,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/rel)==h,rel
    report=read(OUT/'evaluation.json');assert report['eligible_for_offline_candidate'] and report['gains']==1 and report['regressions']==0
    specs=read(OUT/'dataset.json')['clips'];sections=[];checks=[]
    for s in specs:
        cid=s['id'];changed=[r['index'] for r in report['changes'] if r['clip_id']==cid]
        if not changed:continue
        labels={}
        for r in report['rows']:
            if r['clip_id']==cid:labels.setdefault(r['index'],[]).append(r)
        indices=set(changed)|{max(0,min(changed)-1),min(len(s['times'])-1,max(changed)+1)}
        if cid=='fitinspires-front-follow':indices|={75,70}
        fs=read(OUT/cid/'frames.json')['frames']
        checks.append(dict(id=cid,**render(s,fs,labels,OUT/'preview'/cid,indices,['joint_review_v7_6','joint_review_v7_6_1'],['V7.6 guard','V7.6.1 / provisional recovery'])))
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{s["title"]}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图与已有人工参考；中：V7.6；右：V7.6.1。完整片段，保持原片段帧率。</p><details><summary>查看新增显示帧及相邻边界</summary>{cards}</details>')
    packet=build_packet(specs,report)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.6.1 右肘恢复候选</title>
<style>body{{max-width:1250px;margin:28px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f4f5f5;color:#26353d}}video,img{{width:100%;max-width:1200px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bcc7cb;padding:9px;text-align:left}}figure{{margin:20px 0}}.note{{background:white;padding:18px;border-left:4px solid #a77d41}}a{{color:#176680}}</style>
<h1>V7.6.1：恢复正面第 75 帧右肘，保留左肘遮挡修正</h1><p class="note">527 帧、187 个已有标注点对比：相对 V7.6 新增 1 个确认改善，0 个标注退化。左肘 70–79 帧显隐保持不变。候选还增加了 22 个未标注点的显示，需人工复核；未接入默认工作台。</p>
<h2>先纠正“多一次切换”的解释</h2><p>此前 foreground 候选被“总切换不能增加”的规则拒绝。检查发现多出的 1 次切换来自新正面片段右肘在第 69 帧恢复，之后连续显示至 84 帧，共 16 帧、时间戳跨度 0.30 秒。它不是短暂闪现，但是否恢复过早仍需人工确认。</p>
<p>本轮在执行前登记了新的准入条件：不新增短展示段、保留原有显示点、每个新增显示点必须有当帧前景证据，并在已有标注上无退化。总切换仍如实记录，不再将有持续证据的恢复自动视为不稳定。此前拒绝记录和规则保留，没有重写旧结果，也没有补齐 57–68 帧来降低切换数字。</p>
<h2>具体收紧了什么</h2><p>沿用 V7.6 的五个图像变体、正反向跟踪前景检查及恢复确认；额外要求当前帧本身存在前景放行证据。旧男教练第 3、4 帧虽然曾因前面证据而提前通过恢复计时，但当帧无前景修正证据，本轮不再放行。模型坐标、置信度、时间戳和历史字段全部保留。</p>
<table><tr><th>检查项</th><th>V7.6</th><th>V7.6.1</th></tr><tr><td>旧 142 点：可见却隐藏 / 遮挡却显示</td><td>10 / 3</td><td>10 / 3</td></tr><tr><td>新 45 点：可见却隐藏 / 遮挡却显示</td><td>10 / 0</td><td>9 / 0</td></tr><tr><td>全片显隐切换</td><td>75</td><td>76</td></tr><tr><td>短展示段</td><td>0</td><td>0</td></tr></table>
<p>所有肩、腕记录不变；已确认的左肘修正保留。全片只有右肘新增显示：旧男教练 123–129 帧（原有显示段的延长）；新正面片段 69–84 帧（新恢复段）。共 23 点，其中仅新正面第 75 帧已有可见标注，其余 22 点不能直接宣称改善。</p>
<h2>接下来复核 25 个右肘点</h2><p><a href="right-elbow-human-review-25/index.html">打开原图复核包</a>：旧片 122–130 帧 9 点；新片 68–74、76–84 帧 16 点。包含全部 22 个未标注新增显示点和 3 个外侧边界点；已标注的第 75 帧不重复填写。只看运动员自身右肘，能定位才点中心，明确遮挡选遮挡，看不清选不确定。</p>
<p>新片在第 84 帧结束，缺少后续退出边界，不能据此确认完整恢复周期。导出 joint-availability-v7-6-1-right-elbow-25-human-reviewed.json。现有 187 点仍是有效参考集，本包未填答案，暂不增加标注数量。</p>
{''.join(sections)}<p>这是已见样本上的开发候选，前景深度和同模型图像一致性不是物理可见性的保证。接入默认工作台前仍需另一未见来源验证。</p>
<p><a href="evaluation.json">完整评估</a> · <a href="manifest.json">新准入条件及变更理由</a> · <a href="export-validation.json">视频和复核包检查</a> · <a href="../joint-availability-v7-6/evaluation.json">保留的上一轮结果</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    write(OUT/'export-validation.json',dict(status='PASS',checked_utc=now(),clips=checks,review_packet=packet,production_promoted=False))
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href') and v and not v.startswith(('https:','#')):assert (OUT/v).is_file(),v
    Links().feed(page)
    for rel,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/rel)==h,rel
    write(OUT/'export-receipt.json',dict(exporter_sha256=digest(Path(__file__)),renderer_sha256=digest(ROOT/'scripts/render_joint_policy_comparison.py'),assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print(OUT/'index.html');print('PASS: 217 full comparison frames, 25 blank right-elbow targets, JS syntax and ZIP integrity.')


if __name__=='__main__':main()
