"""Export boundary ablations and the two still-unlabelled outer boundary points."""
from pathlib import Path
from copy import deepcopy
from html.parser import HTMLParser
import sys,json,shutil,zipfile,re,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
from scripts.run_independent_validation import read,write,digest,now
from scripts.run_joint_availability_v7_6_2 import OUT,BASE,FIELDS
from scripts.render_joint_policy_comparison import render
from scripts.build_v7_2_target_review import validate_labels


def build_packet(specs,report):
    folder=OUT/'right-elbow-boundary-human-review-2';folder.mkdir();(folder/'images').mkdir();(folder/'clips').mkdir()
    known={(r['clip_id'],r['index'],r['joint']) for r in report['rows']};groups=[];context=[];clips=[];selection=[]
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-6-2-right-elbow-boundary-2',dataset_sha256=digest(OUT/'dataset.json'),
        status='DRAFT',human_attestation=False,reviewer_profile_required=True,reviewer=dict(name='',kind='general',qualification='',qualification_verified=False,reviewed_at=''),frames=[])
    for spec in specs:
        cid=spec['id'];changed={r['index'] for r in report['changes'] if r['clip_id']==cid and r['joint']==14}
        if not changed:continue
        possible=changed|{min(changed)-1,max(changed)+1}
        targets=sorted(i for i in possible if 0<=i<len(spec['times']) and (cid,i,14) not in known)
        gid=cid+'-right-elbow';groups.append(dict(id=gid,clip_id=cid,joint='14',start=min(targets),end=max(targets),title=spec['title']+' · 右肘'))
        selection.append(dict(clip_id=cid,changed_frames=sorted(changed),targets=targets,clip_ends_at=len(spec['times'])-1,post_change_frame_available=max(changed)+1<len(spec['times'])))
        cap=cv2.VideoCapture(str(ROOT/spec['path']));context_ids=set(range(max(0,min(targets)-2),min(len(spec['times']),max(targets)+3)))
        for i,t in enumerate(spec['times']):
            ok,im=cap.read();assert ok
            if i not in context_ids:continue
            name=f'images/{cid}-{i:04d}.png';assert cv2.imwrite(str(folder/name),im);h=digest(folder/name)
            context.append(dict(clip_id=cid,frame_index=i,t=t,group_id=gid,image=name,image_sha256=h,is_target=i in targets))
            if i in targets:template['frames'].append(dict(key=f'{cid}/{i}/14',clip_id=cid,frame_index=i,t=t,image=name,source_sha256=spec['sha256'],image_sha256=h,
                width=spec['video']['width'],height=spec['video']['height'],target_joint='14',group_id=gid,joints={'14':dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note=''))
        cap.release();video=f'clips/{cid}.mp4';shutil.copyfile(ROOT/spec['path'],folder/video);assert digest(folder/video)==spec['sha256']
        clips.append(dict(id=cid,title=spec['title'],video=video,url=spec['url'],fps=spec['video']['fps'],source_start=spec['source_start'],roi=spec['roi'],conditions='只复核运动员自身右肘中心，原视频和邻帧仅作上下文，不猜当帧看不清的点。'))
    assert len(template['frames'])==2
    payload=dict(template=template,groups=groups,clips=clips,context=context,title='2 帧 · 右肘外侧边界复核',notice='每帧只判断运动员自身右肘中心。能可靠定位才点击，明确被挡住选遮挡，看不清选不确定。本包不展示模型或旧标注答案。')
    page=(ROOT/'scripts/target_joint_review_v7_3.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (folder/'index.html').write_text(page,encoding='utf-8');write(folder/'labels-template.json',template);write(folder/'context-frames.json',context)
    (folder/'使用说明.txt').write_text('只复核两个右肘点：旧男教练第 131 帧、新正面片段第 67 帧。\n按运动员自身左右。能可靠定位才点击中心，明确遮挡选遮挡，看不清选不确定。\n填写姓名、勾选本人确认并导出 joint-availability-v7-6-2-right-elbow-boundary-2-human-reviewed.json。\n只看原图，不要求答案与相邻帧一致。旧片在 131 帧结束，无法用本片判断后续退出时刻。\n',encoding='utf-8')
    for script in re.findall(r'<script[^>]*>(.*?)</script>',page,re.S):subprocess.run(['node','--check'],input=script,encoding='utf-8',capture_output=True,check=True)
    try:validate_labels(template,template)
    except ValueError:pass
    else:raise AssertionError('Draft accepted')
    fixture=deepcopy(template);fixture.update(status='HUMAN_REVIEWED',human_attestation=True);fixture['reviewer'].update(name='IN_MEMORY_SCHEMA_TEST',reviewed_at=now())
    for f in fixture['frames']:f['joints']['14']['status']='uncertain'
    validate_labels(fixture,template)
    write(folder/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',selection=selection,assets={p.relative_to(folder).as_posix():digest(p) for p in folder.rglob('*') if p.is_file()}))
    with zipfile.ZipFile(OUT/'right-elbow-boundary-human-review-2.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in folder.rglob('*'):
            if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    with zipfile.ZipFile(OUT/'right-elbow-boundary-human-review-2.zip') as z:
        assert z.testzip() is None
        for p in folder.rglob('*'):
            if p.is_file():assert z.read(folder.name+'/'+p.relative_to(folder).as_posix())==p.read_bytes()
    return dict(target_count=2,selection=selection,blank=True,previously_unlabelled=True,draft_rejected=True,js_syntax='PASS',zip_exact=True,ui_runtime_tested=False)


def main():
    for rel,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/rel)==h,rel
    top=read(OUT/'evaluation.json');assert top['selected_mode']=='both';report=read(OUT/'both/evaluation.json');specs=read(OUT/'dataset.json')['clips']
    sections=[];videos=[]
    for s in specs:
        cid=s['id'];changed=[c['index'] for c in report['changes'] if c['clip_id']==cid]
        if not changed:continue
        labels={}
        for r in report['rows']:
            if r['clip_id']==cid:labels.setdefault(r['index'],[]).append(r)
        indices=set(range(max(0,min(changed)-2),min(len(s['times']),max(changed)+3)))
        if cid=='fitinspires-front-follow':indices.add(75)
        videos.append(dict(id=cid,**render(s,read(OUT/'both'/cid/'frames.json')['frames'],labels,OUT/'preview'/cid,indices,list(FIELDS.values()),['V7.6.1','V7.6.2 / provisional boundary'])))
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{s["title"]}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图与已有人工标注；中：V7.6.1；右：V7.6.2。保持完整片段帧数和帧率。</p>{cards}')
    packet=build_packet(specs,report)
    table=''.join(f'<tr><td>{r["mode"]}</td><td>{r["gains"]}</td><td>{r["regressions"]}</td><td>{r["transitions"]["v7_6_2"]}</td><td>{"采用为待复核离线候选" if r["mode"]=="both" else "保留消融对照"}</td></tr>' for r in top['results'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.6.2 右肘边界修正</title>
<style>body{{max-width:1250px;margin:28px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f4f5f5;color:#26353d}}video,img{{width:100%;max-width:1200px}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #bcc7cb;padding:9px;text-align:left}}figure{{margin:22px 0}}.note{{background:white;padding:18px;border-left:4px solid #a47c41}}a{{color:#176680}}</style>
<h1>第 130 帧与第 68 帧右肘恢复显示</h1><p class="note">527 帧、212 个有效标注点回归：相对 V7.6.1 新增 2 个确认改善，0 个标注点退化。全片仅 3 个右肘点改变：旧男教练 130、131 帧和新正面 68 帧。第 131 帧尚未标注，候选仍待复核；未接入默认工作台。</p>
<h2>进入与保持分别处理</h2><p>较快进入仍需 3 帧连续证据，时间跨度要求从普通恢复的 0.05 秒缩短至约 0.033 秒，但只对更严格的前景证据生效：图像变体间距、与基准位置偏差、正反向位置偏差阈值均收紧为原来一半，前景深度间隔要求加倍。新正面 66–68 帧连续通过，68 帧才显示，不回填 66、67 帧。</p>
<p>短时保持只允许已显示且有严格前景证据的点继续显示。保持阶段最低图像分数为 3.125，进入仍为 3.75；当帧仍须通过上述更严格的空间、前景和双向置信度检查。最长保持 0.05 秒，从最后一次严格证据计算，较低分保持帧不能不断续期。硬失败或时间断点立即停止保持，不插值、不改坐标。</p>
<p>旧片第 129 帧提供严格证据锚点；130、131 帧的当前图像仍满足收紧后的检查，因此分别获得约 0.017、0.033 秒的短时保持。两帧都使用自己的当前图像证据；第 131 帧是否真实可见仍需人工确认。</p>
<h2>消融对比</h2><table><tr><th>方案</th><th>确认改善</th><th>确认退化</th><th>显隐切换</th><th>处理</th></tr>{table}</table>
<table><tr><th>参考集</th><th>V7.6.1：可见却隐藏 / 遮挡却显示</th><th>V7.6.2</th></tr><tr><td>旧 151 点</td><td>11 / 3</td><td>10 / 3</td></tr><tr><td>新 61 点</td><td>10 / 0</td><td>9 / 0</td></tr></table>
<p>所有原有显示点保留，肩部、腕部和原始坐标不变；已确认的左肘 70–79 帧边界及右肘恢复改善保留。短展示段仍为 0。总切换从 76 降至 75，是因为旧片末端右肘持续显示到片段结束，并不能据此证明完整退出过程更稳定。</p>
<h2>只需再复核 2 个右肘点</h2><p><a href="right-elbow-boundary-human-review-2/index.html">打开两帧原图复核包</a>：旧男教练第 131 帧（新增显示、尚无标注），新正面第 67 帧（恢复前一帧、尚无标注）。第 130、68 帧已有可见标注，不重复填写。只看运动员自身右肘；能定位才点击，明确遮挡选遮挡，看不清选不确定。</p>
<p>导出 joint-availability-v7-6-2-right-elbow-boundary-2-human-reviewed.json。旧片止于 131 帧，没有后续画面可验证真实退出；新片也缺少完整后续动作。因此本轮仍是定向开发回归，不能称为未见来源泛化验证。</p>
{''.join(sections)}<p><a href="both/evaluation.json">完整逐点评估</a> · <a href="manifest.json">运行前规则及选择条件</a> · <a href="evaluation.json">三组消融结果</a> · <a href="export-validation.json">导出检查</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8');write(OUT/'export-validation.json',dict(status='PASS',checked_utc=now(),videos=videos,review_packet=packet,production_promoted=False))
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href') and v and not v.startswith(('https:','#')):assert (OUT/v).is_file(),v
    Links().feed(page)
    for rel,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/rel)==h,rel
    write(OUT/'export-receipt.json',dict(exporter_sha256=digest(Path(__file__)),renderer_sha256=digest(ROOT/'scripts/render_joint_policy_comparison.py'),assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print(OUT/'index.html');print('PASS: 217 complete comparison frames, two blank review targets, JS syntax and ZIP integrity.')


if __name__=='__main__':main()
