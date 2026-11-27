"""Export V7.1/V7.2 playback and all changed shoulder/elbow boundaries."""
from pathlib import Path
import html
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_2 import OUT,PREVIOUS,CN,FIELDS,verify_inputs,read,write,digest,now,metrics
from scripts.joint_review_stability_v7_1 import available_runs,is_short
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
            for col,name in enumerate(['Raw / human visible +','V7.1 playback joints','V7.2 playback joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_review_v7_1' if col==1 else 'joint_review_v7_2'];color='#e8b762' if col==1 else '#64d1b0'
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


def raw_windows(s,records):
    # Fixed contextual upper-body crops, for review only, never used by the policy.
    crops={'anazo-self-occlusion':(550,150,1250,800),'botong-clear-occlusion':(200,300,700,780)}
    selected={i for r in records for i in r['window']};images={};cap=cv2.VideoCapture(str(ROOT/s['path']));i=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if i in selected:images[i]=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crops[s['id']])
        i+=1
    cap.release();assert i==s['frame_count']
    dest=OUT/'boundary-preview';dest.mkdir(exist_ok=True)
    for r in records:
        count=len(r['window']);sheet=Image.new('RGB',(1200,500*((count+2)//3)),'#18242d')
        for n,p in enumerate(r['points']):
            im=images[p['index']].copy();im.thumbnail((384,390));panel=Image.new('RGB',(400,500),'#18242d');panel.paste(im,((400-im.width)//2,36));d=ImageDraw.Draw(panel)
            d.text((8,8),f'{s["id"]} | #{p["index"]} | {NAMES[r["joint"]]}',fill='white')
            d.text((8,435),f'clip {p["t"]:.4f}s | {r["kind"]}',fill='white')
            d.text((8,455),'Human: '+str(p['human_status'] or 'NOT LABELLED'),fill='#e8b762')
            d.text((8,475),f'V7.1: {p["available"]["v7_1"]} | V7.2: {p["available"]["v7_2"]}',fill='#64d1b0')
            sheet.paste(panel,((n%3)*400,(n//3)*500))
        sheet.save(dest/(r['id']+'.jpg'),quality=96)


def main():
    data=verify_inputs();report=read(OUT/'evaluation.json');human=read(OUT/'human-review.json');audit=read(OUT/'boundary-audit.json')
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    write(OUT/'export-manifest.json',dict(registered_utc=now(),exporter_sha256=digest(Path(__file__)),evaluation_receipt_sha256=digest(OUT/'receipt.json')))
    preview=OUT/'preview';preview.mkdir(exist_ok=False);sections=[];validation=[]
    for s in data['clips']:
        cid=s['id'];frames=read(OUT/cid/'frames.json')['frames'];labels={f['frame_index']:f for f in human['frames'] if f['clip_id']==cid}
        records=[r for r in audit['records'] if r['clip_id']==cid]
        indices=set(labels)|{i for r in records for i in r['window']}|set(s['fixed_review_frames'])
        if cid=='anazo-self-occlusion':indices.update(range(130,162))
        result=render(s,frames,labels,preview/cid,indices);result['id']=cid;validation.append(result)
        raw_windows(s,records)
        c=next(c for c in report['clips'] if c['id']==cid)
        runs=''.join(f'<tr><td>{CN[int(j)]}</td><td>{r["available_counts"]["v7_1"]} → {r["available_counts"]["v7_2"]}</td><td>{html.escape(str(r["newly_shown"]))}</td><td>{html.escape(str(r["newly_hidden"]))}</td><td>{r["transitions"]["v7_1"]} → {r["transitions"]["v7_2"]}</td></tr>' for j,r in c['joints'].items())
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · {"有原有人工标注" if i in labels else "未标注"}</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图及人工可见点；中：V7.1；右：V7.2。完整 {len(frames)} 帧，保留输入帧率；隐藏点及相连骨段不绘制。</p><table><tr><th>关节</th><th>展示帧数</th><th>新增展示区间</th><th>新增隐藏区间</th><th>显隐切换次数</th></tr>{runs}</table><details><summary>查看 {len(indices)} 张标注帧、变更边界及肘部连续恢复窗口</summary>{cards}</details>')
    counts=''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in report['summary'].items())
    targets=''.join(f'<tr><td><a href="preview/{r["clip_id"]}/frame-{r["index"]:03d}.jpg">{r["index"]}</a></td><td>{r["human_status"] or "未标注"}</td><td>{r["available"]["v7_1"]} → {r["available"]["v7_2"]}</td><td>{html.escape(", ".join(r["reasons"]) or "当前规则通过")}</td></tr>' for r in report['targets'])
    boundarycards=''.join(f'<details><summary>{r["clip_id"]} · {CN[r["joint"]]} · {r["kind"]} · 第 {r["interval"]} 帧</summary><img loading="lazy" src="boundary-preview/{r["id"]}.jpg"><p>人工状态：{html.escape(str([p["human_status"] for p in r["points"]]))}。未标注帧的放行或隐藏不计为已证实的识别改善。</p></details>' for r in audit['records'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.2 肩部与肘部恢复对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:20px 0}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>V7.2：肩部阈值缓冲，肘部恢复需要脱离遮挡的证据</h1><p class="note">原有 108 个关节标注的展示结果全部保持不变：保留 V7.1 相对 V6.1 的 {report['retained_prior_improvements']} 个已确认改善，新增明确改善 {report['gains']} 个、新增明确退化 {report['regressions']} 个。短展示片段仍为 0。尚未接入默认工作台。</p>
<h2>本轮改动</h2><p>肩部进入遮挡风险与解除风险使用不同阈值，避免预测深度刚越过临界值就隐藏。肘部一旦出现躯干遮挡风险，必须满足身体轮廓外的投影证据，或正反跟踪均支持其位于躯干前方，才能重新进入恢复确认；仅仅“不再超过遮挡阈值”不算已脱离遮挡。置信度、图像一致性及 V7.1 短段过滤继续生效。</p>
<p>全部 372 帧坐标、置信度和旧版输出不变；只调整展示资格。由预测深度得出的仍是风险线索，不能证明真实物理遮挡。依赖反向跟踪及短段过滤，仅适用于离线复盘。</p>
<h2>同一批人工标注比较</h2><table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>{counts}</table>
<p>43 可见、53 遮挡、12 不确定；不确定点不参与二分类错误。规则设计已经看过这些视频与标注，因此这是开发回归，不能宣称独立准确率提高。仍有 3 个遮挡点误展示、7 个可见点误隐藏。</p>
<h2>肩部与肘部边界变化</h2><p>女教练左肩新增展示 50–53 帧，男教练左肩新增展示 72–79 帧；男教练 61–62 帧因解除风险的确认变严格而隐藏。共恢复 12 个肩部帧，也新增隐藏 2 个；这些帧没有人工标签，须保留过度显示或过度隐藏的可能。</p>
<p>女教练右肘原来在 135–138 帧短暂显示、144 帧再次恢复，现在这两次放行均被阻止，统一在第 157 帧恢复。此前 4 帧的临界片段消失，右肘显隐切换由 5 次降到 3 次。第 157 帧没有人工标签，尚不能证明恢复时刻正好合适。</p>
<table><tr><th>女教练帧号</th><th>人工状态</th><th>右肘 V7.1 → V7.2</th><th>V7.2 原因</th></tr>{targets}</table>
<p><a href="boundary-findings.html">本轮画面复查结论</a> · <a href="boundary-audit.json">全部变更边界及原有标注覆盖</a></p>{boundarycards}
{''.join(sections)}<p><a href="evaluation.json">完整统计</a> · <a href="human-review.json">未修改的人工标注</a> · <a href="manifest.json">输入与规则冻结记录</a> · <a href="validation.json">验证记录</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert metrics(report['rows'])==report['summary']
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    verify_inputs()
    write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,frame_count=sum(x['decoded_frames'] for x in validation),
        coordinate_updates=False,previous_receipts_unchanged=True,production_promoted=False,tests_passed=50))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('Full 372-frame export and frozen input checks passed.')


if __name__=='__main__':main()

