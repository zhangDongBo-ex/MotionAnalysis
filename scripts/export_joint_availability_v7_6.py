"""Export the selected elbow guard and a raw-only review of its unlabelled boundary."""
from pathlib import Path
from copy import deepcopy
from html.parser import HTMLParser
import sys,json,shutil,zipfile,re,subprocess
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
from PIL import Image,ImageDraw
from scripts.run_independent_validation import read,write,digest,now
from scripts.run_joint_availability_v7_6 import OUT,OLD
from scripts.build_v7_2_target_review import validate_labels

NAMES={11:'L shoulder',12:'R shoulder',13:'L elbow',14:'R elbow',15:'L wrist',16:'R wrist'}


def render(spec,frames,labels,dest,indices,title):
    dest.mkdir();cap=cv2.VideoCapture(str(ROOT/spec['path']));crop=spec['preview_crop'];scale=min(384/(crop[2]-crop[0]),400/(crop[3]-crop[1]));ox=(400-(crop[2]-crop[0])*scale)/2
    def pt(xy):return (ox+(xy[0]-crop[0])*scale,32+(xy[1]-crop[1])*scale)
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1200x560','-r',str(spec['video']['fps']),'-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'comparison.mp4')],stdin=subprocess.PIPE)
    try:
        for i,f in enumerate(frames):
            ok,im=cap.read();assert ok
            raw=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crop);raw=raw.resize((round(raw.width*scale),round(raw.height*scale)))
            sheet=Image.new('RGB',(1200,560),'#18242d')
            for col,label in enumerate(['Raw / human reference','V7.5.1',title]):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(ox),32));draw=ImageDraw.Draw(panel);draw.text((8,8),label,fill='white')
                if col:
                    field='joint_review_v7_5_1' if col==1 else 'joint_review_v7_6';mask=f[field];color='#e8b762' if col==1 else '#64d1b0'
                    def joint(j):return pt([f['landmarks'][j][0]*spec['video']['width'],f['landmarks'][j][1]*spec['video']['height']])
                    for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16)]:
                        if all(mask[str(j)]['review_available'] for j in (a,b)):draw.line([joint(a),joint(b)],fill=color,width=2)
                    for n,j in enumerate(NAMES):
                        r=mask[str(j)]
                        if r['review_available']:
                            x,y=joint(j);draw.ellipse((x-3,y-3,x+3,y+3),outline='white');draw.text((x+5,y-8),str(j),fill=color)
                        draw.text((8+n%2*196,460+n//2*24),NAMES[j]+': '+('shown' if r['review_available'] else 'hidden'),fill=color if r['review_available'] else '#b9bec3')
                else:
                    refs=labels.get(i,[])
                    for n,r in enumerate(refs):
                        draw.text((8+n%2*196,460+n//2*24),NAMES[r['joint']]+': '+r['human_status'],fill='white')
                        if r['human_status']=='visible':
                            x,y=pt(r['human_xy']);draw.line([(x-4,y),(x+4,y)],fill='#ff7fbc',width=2);draw.line([(x,y-4),(x,y+4)],fill='#ff7fbc',width=2)
                    if not refs:draw.text((8,468),'No human annotation on this frame',fill='#b9bec3')
                draw.text((8,438),f'#{i} | clip {f["t"]:.3f}s | source {spec["source_start"]+f["t"]:.3f}s',fill='white');sheet.paste(panel,(col*400,0))
            proc.stdin.write(np.array(sheet).tobytes())
            if i in indices:sheet.save(dest/f'frame-{i:03d}.jpg',quality=94)
        assert not cap.read()[0]
    finally:cap.release();proc.stdin.close()
    assert proc.wait()==0
    cap=cv2.VideoCapture(str(dest/'comparison.mp4'));count=0;fps=cap.get(cv2.CAP_PROP_FPS)
    while cap.read()[0]:count+=1
    cap.release();assert count==len(frames) and abs(fps-spec['video']['fps'])<.001
    return dict(decoded_frames=count,fps=fps,selected_frames=sorted(indices))


def packet(spec,report):
    cid=spec['id'];folder=OUT/'left-elbow-boundary-human-review-9';folder.mkdir();(folder/'images').mkdir();(folder/'clips').mkdir()
    refs={(r['clip_id'],r['index'],r['joint']) for r in report['rows']}
    changed={c['index'] for c in report['changes'] if c['clip_id']==cid and c['joint']==13}
    assert changed==set(range(71,79))
    targets=sorted(i for i in changed|{min(changed)-1,max(changed)+1} if (cid,i,13) not in refs);assert len(targets)==9
    context_indices=range(min(targets)-2,max(targets)+3);context=[]
    group=dict(id='left-elbow-boundary',clip_id=cid,joint='13',start=min(targets),end=max(targets),title='正面片段 · 左肘边界')
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-6-left-elbow-boundary-9',dataset_sha256=digest(OUT/'dataset.json'),status='DRAFT',human_attestation=False,
        reviewer_profile_required=True,reviewer=dict(name='',kind='general',qualification='',qualification_verified=False,reviewed_at=''),frames=[])
    cap=cv2.VideoCapture(str(ROOT/spec['path']))
    for i,t in enumerate(spec['times']):
        ok,im=cap.read();assert ok
        if i not in context_indices:continue
        name=f'images/{cid}-{i:04d}.png';assert cv2.imwrite(str(folder/name),im);h=digest(folder/name)
        context.append(dict(clip_id=cid,frame_index=i,t=t,group_id=group['id'],image=name,image_sha256=h,is_target=i in targets))
        if i in targets:template['frames'].append(dict(key=f'{cid}/{i}/13',clip_id=cid,frame_index=i,t=t,image=name,source_sha256=spec['sha256'],image_sha256=h,
            width=spec['video']['width'],height=spec['video']['height'],target_joint='13',group_id=group['id'],joints={'13':dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note=''))
    cap.release();video=f'clips/{cid}.mp4';shutil.copyfile(ROOT/spec['path'],folder/video)
    clips=[dict(id=cid,title=spec['title'],video=video,url=spec['url'],fps=spec['video']['fps'],source_start=spec['source_start'],roi=[.25,.35,.5,.8],conditions='只复核运动员自身左肘。原片和邻帧仅作上下文，不能代替当帧可见性判断。')]
    payload=dict(template=template,groups=[group],clips=clips,context=context,title='9 帧 · 左肘边界复核',notice='每帧只判断左肘中心：能可靠定位就点击，明确遮挡选遮挡，模糊或不确定选不确定。无需让相邻帧答案一致。本包不展示模型答案。')
    page=(ROOT/'scripts/target_joint_review_v7_3.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (folder/'index.html').write_text(page,encoding='utf-8');write(folder/'labels-template.json',template);write(folder/'context-frames.json',context)
    (folder/'使用说明.txt').write_text('只复核运动员自身左肘，共 9 帧：70–74、76–79。75 帧已有人工作答，不重复计数。\n能可靠定位才点击中心，明确遮挡选遮挡，看不清选不确定。\n填写姓名、勾选本人确认后导出 joint-availability-v7-6-left-elbow-boundary-9-human-reviewed.json。\n这些帧因候选规则变化而选中，不是独立测试样本；页面只显示原图。\n',encoding='utf-8')
    try:validate_labels(template,template)
    except ValueError:pass
    else:raise AssertionError('Draft accepted')
    fixture=deepcopy(template);fixture.update(status='HUMAN_REVIEWED',human_attestation=True);fixture['reviewer'].update(name='IN_MEMORY_SCHEMA_TEST',reviewed_at=now())
    for f in fixture['frames']:f['joints']['13']['status']='uncertain'
    validate_labels(fixture,template)
    for script in re.findall(r'<script[^>]*>(.*?)</script>',page,re.S):subprocess.run(['node','--check'],input=script,encoding='utf-8',capture_output=True,check=True)
    write(folder/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',selection='Changed unlabelled frames plus immediate outside boundaries, excluding the already-labelled frame 75.',targets=targets,model_answers_prefilled=False,
        assets={p.relative_to(folder).as_posix():digest(p) for p in folder.rglob('*') if p.is_file()}))
    with zipfile.ZipFile(OUT/'left-elbow-boundary-human-review-9.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in folder.rglob('*'):
            if p.is_file():z.write(p,Path(folder.name)/p.relative_to(folder))
    with zipfile.ZipFile(OUT/'left-elbow-boundary-human-review-9.zip') as z:
        assert z.testzip() is None
        for p in folder.rglob('*'):
            if p.is_file():assert z.read(folder.name+'/'+p.relative_to(folder).as_posix())==p.read_bytes()
    return dict(targets=targets,blank=True,model_answers_prefilled=False,js_syntax='PASS',draft_rejected=True,zip_exact=True,ui_runtime_tested=False)


def main():
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    top=read(OUT/'evaluation.json');assert top['selected_mode']=='guard';report=read(OUT/'guard/evaluation.json')
    spec=next(s for s in read(OUT/'dataset.json')['clips'] if s['id']=='fitinspires-front-follow');cid=spec['id'];labels={}
    for r in report['rows']:
        if r['clip_id']==cid:labels.setdefault(r['index'],[]).append(r)
    indices=set(range(69,82))|set(labels)
    frames=read(OUT/'guard'/cid/'frames.json')['frames'];v=render(spec,frames,labels,OUT/'preview',indices,'V7.6 guard / offline candidate')
    fv=render(spec,read(OUT/'foreground'/cid/'frames.json')['frames'],labels,OUT/'foreground-preview',{75},'Foreground hypothesis / NOT selected')
    review=packet(spec,report)
    table=''.join(f'<tr><td>{r["mode"]}</td><td>{r["gains"]}</td><td>{r["regressions"]}</td><td>{r["transitions"]["v7_6"]}</td><td>{"离线候选" if r["mode"]=="guard" else "未采用"}</td></tr>' for r in top['results'])
    cards=''.join(f'<figure><img loading="lazy" src="preview/frame-{i:03d}.jpg"><figcaption>第 {i} 帧{ "（已有人工标注）" if i in labels else "（尚无人工标注）"}</figcaption></figure>' for i in sorted(indices))
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.6 左肘遮挡风险修正</title>
<style>body{{max-width:1250px;margin:26px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26353d;background:#f4f5f5}}video,img{{width:100%;max-width:1200px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bcc7cb;padding:8px;text-align:left}}figure{{margin:22px 0}}.note{{background:white;padding:18px;border-left:4px solid #ad7c3c}}a{{color:#176680}}</style>
<h1>V7.6：收紧前臂重叠时的肘点显示</h1><p class="note">4 个片段共 527 帧、178 个有效人工参考点回归：新增 1 个已标注改善，0 个已标注退化。正面第 75 帧左肘由误显示变为隐藏。只保留 guard 为离线候选；相邻未标注帧仍需复核，未接入默认工作台。</p>
<h2>为什么此前漏判</h2><p>第 75 帧的左肘虽在全身和上半身裁剪观测中较一致，却处于躯干多边形扩展范围之外，已有躯干重叠检查未拦截。前臂投影较短，正反向跟踪均估计腕点在肘点前方、肘点在躯干前表面之后。新增规则将这些相互支持的条件联合用作保守的遮挡风险信号。单目深度未经标定，同模型图像变体也不独立；这里不是直接测得真实遮挡。</p>
<p>规则不读取视频身份、帧号或人工标签。短前臂阈值和深度间距继承现有尺度参数；只有多个图像观测与正反向跟踪同时满足条件才触发，仍使用原恢复确认及最短显示片段过滤。</p>
<h2>前后对比</h2><table><tr><th>参考集</th><th>V7.5.1</th><th>V7.6 guard</th></tr><tr><td>旧 142 点：可见却隐藏 / 遮挡却显示</td><td>10 / 3</td><td>10 / 3</td></tr><tr><td>新 36 点：可见却隐藏 / 遮挡却显示</td><td>10 / 1</td><td>10 / 0</td></tr><tr><td>全片显隐切换 / 短展示段</td><td>75 / 0</td><td>75 / 0</td></tr></table>
<p>全片只有正面片段左肘 71–78 帧的显隐变化，其中 75 帧已有“遮挡”标注，其他 7 帧未标注。原始坐标、置信度和时间戳全部保留，所有肩部和腕部记录不变；第 64、65 帧既有肩部改善保留。旧视频 77–79 帧左肩仍误隐藏，未在本轮放宽。</p>
<h2>同时检查的误隐藏候选</h2><table><tr><th>候选</th><th>确认改善</th><th>确认退化</th><th>显隐切换</th><th>处理</th></tr>{table}</table>
<p>foreground 候选还可恢复正面第 75 帧右肘，但会恢复旧男教练第 3–4、123–129 帧右肘，以及新正面第 69–84 帧右肘。25 个新增显示点中仅 1 个有人工标注，且总切换增加 1 次，因此未满足事先登记的稳定性条件。image_confidence 候选另外恢复新正面第 12–18 帧右肘，没有增加已标注改善，也未采用。两组失败于准入条件的结果原样保留，没有按结果改变条件。</p>
<details><summary>未采用的前景放行候选，第 75 帧对照</summary><img src="foreground-preview/frame-075.jpg"><a href="foreground/evaluation.json">完整候选结果</a></details>
<h2>当前离线候选完整片段</h2><video controls preload="metadata" src="preview/comparison.mp4"></video><p>左：原图与人工参考；中：V7.5.1；右：V7.6 guard。完整 85 帧，保持发布片段的 50 fps，不据此断言拍摄原速。</p>{cards}
<h2>下一步只复核 9 个左肘点</h2><p><a href="left-elbow-boundary-human-review-9/index.html">打开 9 帧原图复核包</a>：70–74、76–79 帧，每帧只看运动员自身左肘。第 75 帧已有标注，不重复填。重点确认新增隐藏是否误伤可见点，以及进入边界是否恰当。页面无模型答案，看不清选“不确定”，不要猜点。导出 joint-availability-v7-6-left-elbow-boundary-9-human-reviewed.json。</p>
<p>所有 178 点均用于本轮开发对比，不能称作独立泛化验证。恢复精确时刻也不能由稀疏标签推断；该短片结束较早，不能验证完整后续恢复。后续若接入工作台，仍需另一未见来源验证。</p>
<p><a href="guard/evaluation.json">逐点评估</a> · <a href="manifest.json">运行前规则及选择条件</a> · <a href="evaluation.json">全部候选结果</a> · <a href="export-validation.json">导出和复核包检查</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    write(OUT/'export-validation.json',dict(status='PASS',created_utc=now(),selected_preview=v,unselected_preview=fv,review_packet=review,production_promoted=False))
    class Links(HTMLParser):
        def handle_starttag(self,tag,attrs):
            for k,v in attrs:
                if k in ('src','href') and v and not v.startswith(('https:','#')):assert (OUT/v).is_file(),v
    Links().feed(page)
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    write(OUT/'export-receipt.json',dict(exporter_sha256=digest(Path(__file__)),assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print(OUT/'index.html');print('PASS: two 85-frame comparison exports, nine blank raw review targets, source receipts and HTML links.')


if __name__=='__main__':main()
