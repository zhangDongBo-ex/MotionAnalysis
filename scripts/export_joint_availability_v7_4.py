"""Export V7.3/V7.4 playback and all changed shoulder/elbow boundaries."""
from pathlib import Path
import html
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_4 import OUT,PREVIOUS,CN,FIELDS,verify_inputs,read,write,digest,now,metrics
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
            for col,name in enumerate(['Raw / human visible +','V7.3 playback joints','V7.4 playback joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_review_v7_3' if col==1 else 'joint_review_v7_4'];color='#e8b762' if col==1 else '#64d1b0'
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
            d.text((8,475),f'V7.3: {p["available"]["v7_3"]} | V7.4: {p["available"]["v7_4"]}',fill='#64d1b0')
            sheet.paste(panel,((n%3)*400,(n//3)*500))
        sheet.save(dest/(r['id']+'.jpg'),quality=96)


def main():
    data=verify_inputs();report=read(OUT/'evaluation.json');audit=read(OUT/'boundary-audit.json')
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    write(OUT/'export-manifest.json',dict(registered_utc=now(),exporter_sha256=digest(Path(__file__)),evaluation_receipt_sha256=digest(OUT/'receipt.json')))
    preview=OUT/'preview';preview.mkdir(exist_ok=False);sections=[];validation=[]
    for s in data['clips']:
        cid=s['id'];frames=read(OUT/cid/'frames.json')['frames'];labels={}
        for r in report['rows']:
            if r['clip_id']==cid:labels.setdefault(r['index'],dict(joints={}))['joints'][str(r['joint'])]=dict(status=r['human_status'],xy=r['human_xy'])
        records=[r for r in audit['records'] if r['clip_id']==cid]
        indices=set(labels)|{i for r in records for i in r['window']}|set(s['fixed_review_frames'])
        indices.update(range(130,162) if cid=='anazo-self-occlusion' else range(59,82))
        result=render(s,frames,labels,preview/cid,indices);result['id']=cid;validation.append(result);raw_windows(s,records)
        c=next(c for c in report['clips'] if c['id']==cid)
        runs=''.join(f'<tr><td>{CN[int(j)]}</td><td>{r["available_counts"]["v7_3"]} → {r["available_counts"]["v7_4"]}</td><td>{html.escape(str(r["newly_shown"]))}</td><td>{html.escape(str(r["newly_hidden"]))}</td><td>{r["transitions"]["v7_3"]} → {r["transitions"]["v7_4"]}</td></tr>' for j,r in c['joints'].items())
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · {"有人工标注，仅覆盖图上列出的关节" if i in labels else "未标注"}</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图及最新人工标注；中：V7.3；右：V7.4。完整 {len(frames)} 帧，保留输入帧率，隐藏点及相连骨段不绘制。</p><table><tr><th>关节</th><th>展示帧数</th><th>新增展示</th><th>新增隐藏</th><th>显隐切换</th></tr>{runs}</table><details><summary>查看 {len(indices)} 张标注帧和边界截图</summary>{cards}</details>')
    def table(stats):
        return '<table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>'+''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in stats.items() if v in ('v7_2','v7_3','v7_4'))+'</table>'
    targets=''.join(f'<tr><td>{r["clip_id"]}</td><td><a href="preview/{r["clip_id"]}/frame-{r["index"]:03d}.jpg">{r["index"]}</a></td><td>{CN[r["joint"]]}</td><td>{r["human_status"] or "未标注"}</td><td>{r["available"]["v7_3"]} → {r["available"]["v7_4"]}</td></tr>' for r in report['targets'])
    remaining=''.join(f'<li>{r["clip_id"]} / 第 {r["index"]} 帧 / {CN[r["joint"]]}：人工 {r["human_status"]}，模型 {"显示" if r["available"]["v7_4"] else "隐藏"}</li>' for r in report['rows'] if r['remaining_conflict'])
    boundarycards=''.join(f'<figure><img src="boundary-preview/{r["id"]}.jpg"><figcaption>{r["clip_id"]} · {CN[r["joint"]]} · 新增展示区间 {r["interval"]}。第 65、77 帧仍为人工可见却隐藏。</figcaption></figure>' for r in audit['records'])
    assert report['gains']==11 and report['regressions']==0
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.4 肩部隐藏范围收窄对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:20px 0}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>V7.4：恢复肩部中段，保留两端遮挡和肘部改善</h1>
<p class="note">男教练左肩 66–76 帧恢复展示，共 11 个已标注可见点；第 63、78–79 帧继续隐藏。142 个最新、不重复的关节标注中，相对 V7.3 确认改善 11 个，明确退化 0 个。仍有第 64、65、77 帧误隐藏，未宣称恢复全部 14 帧。</p>
<h2>规则如何收窄</h2><p>仅针对原来唯一失败原因为“背身远侧肩部风险”的点，增加图像证据解除路径；其他图像失败和肩部遮挡风险不能被覆盖。正反跟踪与三种 RTMW 观测需较强一致，且两个方向的估计深度均小于肩部投影跨度，连续确认后才显示。保持展示时仍要求强图像证据；任一方向深度超过保守边界，立即撤销解除。</p>
<p>第 64 帧的图像变换分歧未达更严格的解除标准，第 65 帧是首个确认帧，第 66 帧才显示；第 77 帧反向深度风险先触发退出。规则未写入视频身份、帧号或人工答案；但阈值设计已看过这批数据，结果仍是开发回归。</p>
<h2>全片与稳定性</h2><p>两段共 372 帧，唯一显示变化是男教练左肩 66–76 帧。女教练全片肩部状态保持不变，两段所有肘腕输出与 V7.3 完全一致，右肘 153–156 帧的改善保留。所有坐标、置信度、历史输出和人工标注原文件均未改动。</p>
<p>新增一个连续展示段，显隐切换总数由 38 增至 40；这两次切换对应恢复区间的进入和退出。短展示段仍为 0，但不能据此宣称感知上完全无闪烁。模型估计深度与观测一致性是风险线索，不是物理遮挡证明。依赖未来帧，仅用于离线复盘，未接入默认工作台或自动测量。</p>
<h2>142 个标注对比</h2>{table(report['summary'])}<p>65 可见、61 遮挡、16 不确定。不确定不计为错误；最新复核的 3 个肘点只计一次，旧标注另存。明确错误 V7.2 为 17 个，V7.3 为 24 个，V7.4 为 13 个；不是独立测试集准确率。</p>
<h3>本次最新 17 点</h3>{table(report['by_batch']['latest17'])}<h3>其余 125 个目标</h3>{table(report['by_batch']['prior125'])}
<h2>关键帧</h2><table><tr><th>片段</th><th>帧号</th><th>关节</th><th>人工状态</th><th>V7.3 → V7.4 显示</th></tr>{targets}</table>
<h2>变更边界原图</h2>{boundarycards}<h2>剩余明确分歧</h2><ul>{remaining}</ul>
<p>下一步优先研究 63/64 和 77/78 附近能否提供更直接的肩部图像证据；当前仍不足以同时恢复 64、65、77 并确定保持两端隐藏。右肘 157–160 仍为人工不确定，不外推确认。</p>
{''.join(sections)}<p><a href="evaluation.json">完整统计</a> · <a href="boundary-audit.json">变更边界</a> · <a href="human-review-original.json">原始 108 点标注</a> · <a href="human-review-prior-targets.json">先前 20 点标注</a> · <a href="human-review-targets.json">最新 17 点标注</a> · <a href="manifest.json">冻结规则及输入</a> · <a href="validation.json">导出校验</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert metrics(report['rows'])==report['summary']
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    verify_inputs()
    write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,frame_count=sum(x['decoded_frames'] for x in validation),coordinate_updates=False,previous_receipts_unchanged=True,production_promoted=False))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('PASS: both full videos decoded, 372 frames at source clip frame rates.')


if __name__=='__main__':main()

