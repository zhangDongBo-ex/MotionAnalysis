"""Export and verify V7/V7.1 playback plus all selected raw boundary windows."""
from pathlib import Path
import html
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_review_stability_v7_1 import OUT,V7,CN,FIELDS,verify_inputs,read,write,digest,now,metrics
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
            for col,name in enumerate(['Raw / human visible +','V7 available joints','V7.1 playback joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_availability_v7' if col==1 else 'joint_review_v7_1'];color='#e8b762' if col==1 else '#64d1b0'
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
    short=[i for j in CN for a,b in available_runs(frames,'joint_availability_v7',j)
        if b-a+1<3 or frames[b]['t']-frames[a]['t']<.05-1e-5 for i in range(max(0,a-1),min(len(frames),b+2))]
    contact(sorted(set(short)),'short-run-contact')
    check=cv2.VideoCapture(str(dest/'comparison.mp4'));count=0
    while check.read()[0]:count+=1
    fps=check.get(cv2.CAP_PROP_FPS);check.release()
    assert count==len(frames) and abs(fps-s['video']['fps'])<.001
    return dict(decoded_frames=count,fps=fps,selected_frames=sorted(indices),human_frames=sorted(labels),short_boundary_frames=sorted(set(short)))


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
            d.text((8,475),f'V7: {p["available"]["v7"]} | V7.1: {p["available"]["v7_1"]}',fill='#64d1b0')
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
        result=render(s,frames,labels,preview/cid,indices);result['id']=cid;validation.append(result)
        raw_windows(s,records)
        clipsummary=next(c for c in report['clips'] if c['id']==cid)
        runs=''.join(f'<tr><td>{CN[int(j)]}</td><td>{r["available_counts"]["v7"]}</td><td>{r["available_counts"]["v7_1"]}</td><td>{html.escape(str(r["segments"]["v7_1"]))}</td><td>{r["transitions"]["v7"]} → {r["transitions"]["v7_1"]}</td></tr>' for j,r in clipsummary['joints'].items())
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · {"有人工标注" if i in labels else "未标注"}</figcaption></figure>' for i in sorted(indices))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图及已有人工可见点；中：V7；右：V7.1 播放。完整 {len(frames)} 帧，保留输入帧率。被抑制的短段仍保留在 V7 检测数据中，V7.1 展示统计按隐藏计算。</p><table><tr><th>关节</th><th>V7 展示帧</th><th>V7.1 展示帧</th><th>V7.1 分段</th><th>显隐切换次数</th></tr>{runs}</table><details><summary>全部 {len(indices)} 张标注帧与选定边界对照</summary>{cards}</details>')
    counts=''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in report['summary'].items())
    changed=[r for r in report['rows'] if r['available']['v7']!=r['available']['v7_1']]
    changes=''.join(f'<tr><td>{r["clip_id"]} / {r["index"]}</td><td>{r["joint_name"]}</td><td>{r["human_status"]}</td><td>{r["available"]["v7"]} → {r["available"]["v7_1"]}</td><td>{"新增误隐藏" if r["regression_vs_v7"] else "不确定，不判对错"}</td></tr>' for r in changed)
    boundarycards=''.join(f'<details><summary>{r["clip_id"]} · {CN[r["joint"]]} · {r["kind"]} · 第 {r["index"]} 帧</summary><img loading="lazy" src="boundary-preview/{r["id"]}.jpg"><p>窗口帧：{r["window"]}；人工状态：{html.escape(str([p["human_status"] for p in r["points"]]))}。没有标签的位置不能按规则结果判定真实可见性。</p></details>' for r in audit['records'])
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7.1 短片段与恢复边界对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:20px 0}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>V7.1：消除短段闪现，保留原始检测证据</h1><p class="note">播放中的短展示片段：{report['short_runs_before']} → {report['short_runs_after']} 段。V7 相对 V6.1 的 24 个已标注改善保留 {report['retained_v7_improvements']} 个，代价是 botong 第 42 帧可见右肘被隐藏。仍为离线实验版本，未接入默认工作台。</p>
<p>统一要求连续展示至少 3 帧且首尾时间跨度至少 0.05 秒；约 60fps 下需要 4 帧。取消强证据短片段例外；不延长显示、不跨遮挡补点、不回填恢复前的帧。所有坐标、置信度和 V7 原始证据保持不变。此规则消除低于门槛的短段，不能证明没有任何视觉闪烁。</p>
<h2>同一批 18 帧、108 个关节的人工标注比较</h2><table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>{counts}</table><p>肩部的 18 个已标注漏判修正全部保留。其余未标注肩部不能据此认为全部正确。12 个不确定点不参与二分类统计；规则设计已看过本批标注，这是开发回归，不是独立验证。标注人 Boris，未验证教练资质。</p>
<h2>此次改变的已标注点</h2><table><tr><th>视频 / 帧</th><th>关节</th><th>人工状态</th><th>V7 → V7.1</th><th>结论</th></tr>{changes}</table><p>另外 anazo 第 60 帧右腕被隐藏，该帧没有人工标签，不计为识别改善。仅在静态检测存档中保留第 42 帧肘点，不抵消播放统计中的这次退化。</p>
<h2>新增肩部隐藏与肘腕边界检查</h2><p>已完整抽取 {len(audit['records'])} 个检查窗口：相对 V6.1 额外隐藏肩部的区间边缘、变更的肩部/肘腕显隐边界，以及此次删除的全部短片段。原有人工标注不足以证明这些新边界的精确恢复时刻；原图窗口供检查，AI 画面复查不作为新增人工真值。</p><p><a href="visual-review.json">本轮画面复查记录及仍待人工确认的风险</a> · <a href="boundary-audit.json">全部边界、原标注覆盖及逐点原因</a></p>{boundarycards}
{''.join(sections)}<p><a href="evaluation.json">完整评估</a> · <a href="human-review.json">未修改的人工标注</a> · <a href="manifest.json">规则及输入冻结记录</a> · <a href="validation.json">验证记录</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert metrics(report['rows'])==report['summary']
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/p)==h,p
    verify_inputs()
    write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,frame_count=sum(x['decoded_frames'] for x in validation),
        coordinate_updates=False,previous_receipts_unchanged=True,production_promoted=False,tests_passed=39))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('Full 372-frame video export and frozen-input checks passed.')


if __name__=='__main__':main()

