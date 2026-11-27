"""Export final entry candidate, failed hypotheses and direct image diagnostics."""
from pathlib import Path
import sys
import html
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_5_1 import OUT,PREVIOUS,SOURCE,IMAGES,verify,read,write,digest,now
from scripts.run_joint_availability_v7_4 import CN
from scripts.joint_availability_v7 import geometry
from scripts.joint_availability_v7_5_1 import local_support
NAMES={11:'L shoulder',12:'R shoulder',13:'L elbow',14:'R elbow',15:'L wrist',16:'R wrist'}

def render(s,frames,labels,dest,indices):
    dest.mkdir(parents=True,exist_ok=False);cap=cv2.VideoCapture(str(ROOT/s['path']))
    crop=s['preview_crop'];scale=min(384/(crop[2]-crop[0]),400/(crop[3]-crop[1]));offset=(400-(crop[2]-crop[0])*scale)/2
    def pixel(p):return (offset+(p[0]-crop[0])*scale,32+(p[1]-crop[1])*scale)
    def pt(p):return pixel((p[0]*s['video']['width'],p[1]*s['video']['height']))
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1200x560',
        '-r',str(s['video']['fps']),'-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'comparison.mp4')],stdin=subprocess.PIPE)
    try:
        for i,f in enumerate(frames):
            ok,im=cap.read();assert ok
            raw=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crop)
            raw=raw.resize((round(raw.width*scale),round(raw.height*scale)))
            row=Image.new('RGB',(1200,560),'#18242d')
            for col,name in enumerate(['Raw / human visible +','V7.4 playback joints','V7.5.1 playback joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_review_v7_4' if col==1 else 'joint_review_v7_5_1'];color='#e8b762' if col==1 else '#64d1b0'
                    for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16)]:
                        if all(mask[str(j)]['review_available'] for j in (a,b)):d.line([pt(lm[a]),pt(lm[b])],fill=color,width=2)
                    for j in CN:
                        if not mask[str(j)]['review_available']:continue
                        x,y=pt(lm[j]);d.ellipse((x-3,y-3,x+3,y+3),outline='white');d.text((x+5,y-8),str(j),fill=color)
                    for n,j in enumerate(CN):
                        r=mask[str(j)];state='shown' if r['review_available'] else 'confirming' if r['state']=='confirming' else 'hidden'
                        d.text((8+(n%2)*196,460+(n//2)*24),NAMES[j]+': '+state,fill=color if r['review_available'] else '#b9bec3')
                elif i in labels:
                    for n,(key,r) in enumerate(labels[i]['joints'].items()):
                        d.text((8+(n%2)*196,460+(n//2)*24),NAMES[int(key)]+': '+r['status'],fill='white')
                        if r['status']=='visible':
                            x,y=pixel(r['xy']);d.line([(x-4,y),(x+4,y)],fill='#ff7fbc',width=2);d.line([(x,y-4),(x,y+4)],fill='#ff7fbc',width=2)
                else:d.text((8,468),'No human annotation on this frame',fill='#b9bec3')
                d.text((8,438),f'#{i} | clip {f["t"]:.4f}s | source {s["source_start"]+f["t"]:.3f}s',fill='white')
                row.paste(panel,(col*400,0))
            proc.stdin.write(np.array(row).tobytes())
            if i in indices:row.save(dest/f'frame-{i:03d}.jpg',quality=94)
        assert not cap.read()[0]
    finally:cap.release();proc.stdin.close()
    assert proc.wait()==0
    def contact(group,prefix):
        for start in range(0,len(group),3):
            batch=group[start:start+3];sheet=Image.new('RGB',(1200,560*len(batch)),'#18242d')
            for n,i in enumerate(batch):
                with Image.open(dest/f'frame-{i:03d}.jpg') as im:sheet.paste(im,(0,560*n))
            sheet.save(dest/f'{prefix}-{start//3}.jpg',quality=94)
    contact(sorted(labels),'human-contact')
    check=cv2.VideoCapture(str(dest/'comparison.mp4'));count=0
    while check.read()[0]:count+=1
    fps=check.get(cv2.CAP_PROP_FPS);check.release()
    assert count==len(frames) and abs(fps-s['video']['fps'])<.001
    return dict(decoded_frames=count,fps=fps,selected_frames=sorted(indices),human_frames=sorted(labels))


def image_evidence(s,frames,rows):
    cid=s['id'];indices=[62,63,64,65,66,76,77,78,79,80];w,h=s['video']['width'],s['video']['height'];cw=int(s['roi'][2]*w)-int(s['roi'][0]*w)
    variants=[read(SOURCE/'results'/cid/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']]
    local=[read(IMAGES/cid/(v+'.json'))['frames'] for v in ['upper','upper-flipped']]
    reverse=read(SOURCE/'results'/cid/'backward.json')['frames'];refs={r['index']:r for r in rows if r['clip_id']==cid and r['joint']==11}
    cap=cv2.VideoCapture(str(ROOT/s['path']));dest=OUT/'image-evidence';dest.mkdir();diagnostics=[];crop=(200,300,700,780)
    for i,f in enumerate(frames):
        ok,raw=cap.read();assert ok
        if i not in indices:continue
        g=geometry(f,reverse[i],w,h,cw);supported,checks=local_support(f,[v[i] for v in local],w,h,g[4],11)
        row=dict(index=i,human_status=refs.get(i,{}).get('human_status'),local_supported=supported,checks=checks,
            final_available=f['joint_review_v7_5_1']['11']['review_available'],reasons=f['joint_review_v7_5_1']['11']['reasons'])
        diagnostics.append(row)
        im=Image.fromarray(cv2.cvtColor(raw,cv2.COLOR_BGR2RGB)).crop(crop);scale=min(384/im.width,390/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)));offset=(400-im.width)//2
        def pt(xy):return (offset+(xy[0]-crop[0])*scale,32+(xy[1]-crop[1])*scale)
        sheet=Image.new('RGB',(1200,530),'#18242d')
        for col,title in enumerate(['Raw / human reference','Original full-body observations','New upper-body observations']):
            panel=Image.new('RGB',(400,530),'#18242d');panel.paste(im,(offset,32));d=ImageDraw.Draw(panel);d.text((8,8),title,fill='white')
            r=refs.get(i)
            if r and r['human_xy']:
                x,y=pt(r['human_xy']);d.line([(x-5,y),(x+5,y)],fill='#ff7fbc',width=2);d.line([(x,y-5),(x,y+5)],fill='#ff7fbc',width=2)
            observations=variants if col==1 else local if col==2 else []
            for n,v in enumerate(observations):
                p=v[i];x,y=pt(p['keypoints'][5]);color=['#65dbc1','#f5ce70','#86b8ff'][n]
                d.ellipse((x-4,y-4,x+4,y+4),outline=color,width=2);d.text((8,458+20*n),f'View {n+1}: peak {p["scores"][5]:.3f}',fill=color)
            d.text((8,432),f'Frame {i} | Human: {row["human_status"] or "unlabelled"}',fill='white')
            if col==0:d.text((8,463),'V7.5.1: '+('shown' if row['final_available'] else 'hidden'),fill='white')
            sheet.paste(panel,(400*col,0))
        sheet.save(dest/f'frame-{i:03d}.jpg',quality=95)
    cap.release();write(OUT/'image-evidence.json',dict(rows=diagnostics,meaning='New observations are same-model crop/flip consistency, not physical visibility or new human labels.'))
    return diagnostics


def main():
    data=verify();top=read(OUT/'evaluation.json');assert top['selected_mode']=='entry'
    report=read(OUT/'entry/evaluation.json');failed=read(ROOT/'data/qa/joint-availability-v7-5/evaluation.json')
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    write(OUT/'export-manifest.json',dict(registered_utc=now(),exporter_sha256=digest(Path(__file__)),evaluation_receipt_sha256=digest(OUT/'receipt.json')))
    preview=OUT/'preview';preview.mkdir(exist_ok=False);sections=[];validation=[];diagnostics=[]
    for s in data['clips']:
        cid=s['id'];frames=read(OUT/'entry'/cid/'frames.json')['frames'];labels={}
        for r in report['rows']:
            if r['clip_id']==cid:labels.setdefault(r['index'],dict(joints={}))['joints'][str(r['joint'])]=dict(status=r['human_status'],xy=r['human_xy'])
        indices=set(labels)|set(s['fixed_review_frames'])
        indices.update(range(59,82) if cid=='botong-clear-occlusion' else range(151,161))
        validation.append(dict(id=cid,**render(s,frames,labels,preview/cid,indices)))
        if cid=='botong-clear-occlusion':diagnostics=image_evidence(s,frames,report['rows'])
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图与最新人工标注；中：V7.4；右：V7.5.1。完整 {len(frames)} 帧，保留输入片段帧率。</p><details><summary>逐帧比较</summary>{cards}</details>')
    failed_table=''.join(f'<tr><td>{r["mode"]}</td><td>{r["gains"]}</td><td>{r["regressions"]}</td><td>未采用</td></tr>' for r in failed['results'])
    metrics=''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/61</td><td>{r["visible_hidden"]}/65</td><td>{r["uncertain_available"]}/16</td></tr>' for v,r in report['summary'].items())
    evidence_rows=''.join(f'<tr><td><a href="image-evidence/frame-{r["index"]:03d}.jpg">{r["index"]}</a></td><td>{r["human_status"]}</td><td>{r["checks"]["local_min_peak"]:.3f}</td><td>{r["checks"]["local_pair_spread_torso"]:.4f}</td><td>{r["local_supported"]}</td><td>{r["final_available"]}</td></tr>' for r in diagnostics)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.5.1 肩部边界图像证据与对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:20px 0}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>V7.5.1：恢复第 64、65 帧，第 77 帧仍待解决</h1>
<p class="note">两段视频 372 帧，最新 142 个不重复标注：相对 V7.4 新增 2 个确认改善、0 个明确退化。全片仅男教练左肩第 64、65 帧由隐藏改为显示。此前 66–76 帧保留，第 63、78–79 帧继续隐藏；第 77 帧仍误隐藏。</p>
<h2>新增图像证据</h2><p>对两段完整视频额外运行上半身裁剪及镜像裁剪 RTMW，共 744 次同帧图像推理，使肩部在模型输入中占更大比例。裁剪由既有姿态生成，不读取人工标注；未替换任何原关节坐标。同一模型的两个图像变体并不是两个独立模型，其一致性也不是遮挡概率。</p>
<h2>为何没有直接采用第一轮候选</h2><table><tr><th>V7.5 假设</th><th>确认改善</th><th>明确退化</th><th>处理</th></tr>{failed_table}</table>
<p>第一轮进入候选恢复 64、65，却额外误显示 61–63；退出候选恢复 77，却误显示 78、79。合用会出现 3 个改善和 5 个退化。失败结果原样保存在 <a href="../joint-availability-v7-5/evaluation.json">首轮评估</a>，没有覆盖或隐藏。</p>
<h2>保留的修正</h2><p>V7.5.1 仅修改进入路径：依靠新增图像证据启动的恢复，必须持续满足该证据，直到原有严格条件也连续确认；不能在首次通过后立即退回宽松保持条件。第 62 帧新增图像一致性失败会切断提前放行，第 63 帧重新开始确认，第 64 帧才展示。第 61 帧短暂候选被原有最短片段过滤剔除。</p>
<p>第 63 帧仍隐藏主要依靠连续确认，并非新模型已经能够直接判定它遮挡。第 77、78、79 帧的新增图像观测都较一致，无法可靠区分退出边界，因此不启用退出放宽。没有按视频身份或帧号指定放行，但方案设计与修订已看过这些开发样本及标签，不是独立验证。</p>
<h2>142 点最新标注对比</h2><table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>{metrics}</table>
<p>明确错误总数由 13 降至 11；65 可见、61 遮挡、16 不确定，重复复核的肘点只计一次。两段所有肘腕输出、女教练肩部显示状态、原始坐标与置信度保持不变。显隐切换仍为 40 次，短展示段为 0。完整离线复盘依赖未来帧，未接入默认工作台或自动测量。</p>
<h2>63/64 与 77/78 图像证据</h2><p>点击帧号查看人工参考、原全身模型观测和新增局部观测。分数未校准，间距以躯干长度归一化；“局部支持”只表示通过该实验一致性检查。</p><table><tr><th>帧号</th><th>人工状态</th><th>局部最小分数</th><th>局部点间距</th><th>局部支持</th><th>最终显示</th></tr>{evidence_rows}</table>
{''.join(sections)}<p><a href="evaluation.json">候选选择记录</a> · <a href="entry/evaluation.json">142 点完整评估</a> · <a href="image-evidence.json">图像诊断数据</a> · <a href="manifest.json">规则冻结记录</a> · <a href="validation.json">导出检查</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    verify();write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,decoded_frames=sum(r['decoded_frames'] for r in validation),coordinate_updates=False,production_promoted=False))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('PASS: both complete videos and all diagnostic images exported.')


if __name__=='__main__':main()

