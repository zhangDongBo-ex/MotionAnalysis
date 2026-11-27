"""Export V7.2/V7.3 playback and all changed shoulder/elbow boundaries."""
from pathlib import Path
import html
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_3 import OUT,PREVIOUS,CN,FIELDS,verify_inputs,read,write,digest,now,metrics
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
            for col,name in enumerate(['Raw / human visible +','V7.2 playback joints','V7.3 playback joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_review_v7_2' if col==1 else 'joint_review_v7_3'];color='#e8b762' if col==1 else '#64d1b0'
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
            d.text((8,475),f'V7.2: {p["available"]["v7_2"]} | V7.3: {p["available"]["v7_3"]}',fill='#64d1b0')
            sheet.paste(panel,((n%3)*400,(n//3)*500))
        sheet.save(dest/(r['id']+'.jpg'),quality=96)


def main():
    data=verify_inputs();report=read(OUT/'evaluation.json');audit=read(OUT/'boundary-audit.json')
    humans=[read(OUT/name) for name in ('human-review-original.json','human-review-targets.json')]
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    write(OUT/'export-manifest.json',dict(registered_utc=now(),exporter_sha256=digest(Path(__file__)),evaluation_receipt_sha256=digest(OUT/'receipt.json')))
    preview=OUT/'preview';preview.mkdir(exist_ok=False);sections=[];validation=[]
    for s in data['clips']:
        cid=s['id'];frames=read(OUT/cid/'frames.json')['frames'];labels={}
        for human in humans:
            for f in human['frames']:
                if f['clip_id']!=cid:continue
                i=f['frame_index'];entry=labels.setdefault(i,dict(joints={}))
                assert not set(entry['joints'])&set(f['joints'])
                entry['joints'].update(f['joints'])
        records=[r for r in audit['records'] if r['clip_id']==cid]
        indices=set(labels)|{i for r in records for i in r['window']}|set(s['fixed_review_frames'])
        indices.update(range(130,162) if cid=='anazo-self-occlusion' else range(59,82))
        result=render(s,frames,labels,preview/cid,indices);result['id']=cid;validation.append(result)
        raw_windows(s,records)
        c=next(c for c in report['clips'] if c['id']==cid)
        runs=''.join(f'<tr><td>{CN[int(j)]}</td><td>{r["available_counts"]["v7_2"]} → {r["available_counts"]["v7_3"]}</td><td>{html.escape(str(r["newly_shown"]))}</td><td>{html.escape(str(r["newly_hidden"]))}</td><td>{r["transitions"]["v7_2"]} → {r["transitions"]["v7_3"]}</td></tr>' for j,r in c['joints'].items())
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · {"有人工标注（只覆盖图上列出的关节）" if i in labels else "未标注"}</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图及人工可见点；中：V7.2；右：V7.3。完整 {len(frames)} 帧，保留输入帧率；隐藏点及相连骨段不绘制。</p><table><tr><th>关节</th><th>展示帧数</th><th>新增展示区间</th><th>新增隐藏区间</th><th>显隐切换</th></tr>{runs}</table><details><summary>查看 {len(indices)} 张标注帧及连续边界窗口</summary>{cards}</details>')
    def table(stats):
        body=''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in stats.items())
        return '<table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>'+body+'</table>'
    batch=''.join(f'<h3>{name}</h3>{table(report["by_batch"][key])}' for key,name in [('original108','原有 108 个标注'),('targets20','新增 20 个目标标注')])
    targets=''.join(f'<tr><td>{r["clip_id"]}</td><td><a href="preview/{r["clip_id"]}/frame-{r["index"]:03d}.jpg">{r["index"]}</a></td><td>{CN[r["joint"]]}</td><td>{r["human_status"] or "未标注"}</td><td>{r["available"]["v7_2"]} → {r["available"]["v7_3"]}</td></tr>' for r in report['targets'])
    boundarycards=''.join(f'<details><summary>{r["clip_id"]} · {CN[r["joint"]]} · {r["kind"]} · 第 {r["interval"]} 帧</summary><img loading="lazy" src="boundary-preview/{r["id"]}.jpg"><p>窗口内人工状态：{html.escape(str([p["human_status"] for p in r["points"]]))}。未标注位置的变化不能计为已证实改善。</p></details>' for r in audit['records'])
    remaining=''.join(f'<li>{r["clip_id"]} 第 {r["index"]} 帧 {CN[r["joint"]]}：人工 {r["human_status"]}，模型 {"显示" if r["available"]["v7_3"] else "隐藏"}</li>' for r in report['rows'] if r['remaining_conflict'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.3 肩部遮挡与肘部恢复对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:20px 0}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>V7.3：补充背身肩部风险，按图像一致程度确认肘部恢复</h1>
<p class="note">同一批 128 个关节标注，V7.2 → V7.3：新增明确改善 {report['gains']} 个，明确退化 {report['regressions']} 个。原有 108 个标注结果不变。仅离线实验，未接入默认工作台。</p>
<h2>结果</h2><p>男教练左肩第 63、78、79 帧的误显示已消除；女教练右肘第 153 帧恢复显示。女教练全片肩部显示状态保持不变，保留第 50–53 帧已确认的改善，第 54 帧继续隐藏。</p>
<p>全片变化只有男教练左肩 63–79 帧由显示变为隐藏、女教练右肘 153–156 帧由隐藏变为显示。男教练 64–77 帧尚无人工标签，存在过度隐藏风险；右肘 154–160 帧的人工状态为不确定，其中新增显示的 154–156 帧不能算已确认改善。</p>
<p>全部 372 帧坐标、置信度及历史版本输出保持不变；腕部显示状态不变。显隐切换总数 40 → 38，女教练右肘仍为 3 次；不满足最短展示时长的片段为 0。这些是展示稳定性指标，不证明真实遮挡判断全部正确。</p>
<h2>规则</h2><p>肩部：正向与反向预测均提示面部位于肩部中点后方，并且该肩为远侧时，新增背身风险锁定；采用进入/退出阈值，避免仅因肩部投影变宽就解除风险。这些预测深度仅是风险线索。</p>
<p>肘部：保留 V7.2 的遮挡锁定，增加图像一致时的恢复路径。正反跟踪与三种 RTMW 图像观测均须位于身体轮廓外；轮廓缓冲随观测分歧扩大，同时满足置信度、图像质量和深度风险检查。连续确认后再进入既有恢复门控，保留 V7.1 短片段过滤。阈值不是经过校准的误差上限。</p>
<h2>128 个标注合并对比</h2>{table(report['summary'])}<p>48 可见、61 遮挡、19 不确定；不确定不参与二分类错误。仍有 3 个遮挡点误显示、7 个可见点误隐藏。规则开发已经看过这些视频与标注，不能把这次回归称为独立准确率验证。标注者为普通人工复核者，未认证专业教练资质。</p>{batch}
<h2>关键帧</h2><table><tr><th>片段</th><th>帧号</th><th>关节</th><th>人工状态</th><th>V7.2 → V7.3 显示</th></tr>{targets}</table>
<p>135、144 帧继续隐藏，但没有直接人工标签。第 153 帧可见不代表之后各帧均可见；157 帧的精确恢复时刻仍未获人工确认。女教练 153 帧坐标误差仍为约 11.18 像素，本轮没有修改定位。</p>
<h2>变更边界</h2>{boundarycards}<h2>剩余明确分歧</h2><ul>{remaining}</ul>{''.join(sections)}
<p><a href="evaluation.json">完整统计</a> · <a href="boundary-audit.json">边界审计</a> · <a href="human-review-original.json">原有人工标注</a> · <a href="human-review-targets.json">新增人工标注</a> · <a href="manifest.json">冻结输入与规则</a> · <a href="validation.json">导出验证</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert metrics(report['rows'])==report['summary']
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    verify_inputs()
    write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,frame_count=sum(x['decoded_frames'] for x in validation),
        coordinate_updates=False,previous_receipts_unchanged=True,production_promoted=False))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('Full 372-frame export and frozen input checks passed.')


if __name__=='__main__':main()

