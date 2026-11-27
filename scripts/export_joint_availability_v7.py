"""Export raw/V6.1/V7 comparisons and verify frozen development outputs."""
from pathlib import Path
import html
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7 import OUT,OLD,CN,VERSIONS,verify_prior,read,write,digest,now,segments,metrics
from scripts.joint_availability_v7 import RULES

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
            for col,name in enumerate(['Raw / human visible +','V6.1 available joints','V7 available joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks']
                if col:
                    mask=f['joint_review_v6_1' if col==1 else 'joint_availability_v7'];color='#e8b762' if col==1 else '#64d1b0'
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
    short=[i for j in CN for a,b in segments(frames,'joint_availability_v7',j)
        if b-a+1<3 or frames[b]['t']-frames[a]['t']<.05-1e-5 for i in range(max(0,a-1),min(len(frames),b+2))]
    contact(sorted(set(short)),'short-run-contact')
    check=cv2.VideoCapture(str(dest/'comparison.mp4'));count=0
    while check.read()[0]:count+=1
    fps=check.get(cv2.CAP_PROP_FPS);check.release()
    assert count==len(frames) and abs(fps-s['video']['fps'])<.001
    return dict(decoded_frames=count,fps=fps,selected_frames=sorted(indices),human_frames=sorted(labels),short_boundary_frames=sorted(set(short)))


def main():
    data=verify_prior();report=read(OUT/'evaluation.json');labels=read(OUT/'human-review.json')
    for path,sha in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/path)==sha,path
    preview=OUT/'preview';preview.mkdir(exist_ok=False)
    write(OUT/'export-manifest.json',dict(registered_utc=now(),exporter_sha256=digest(Path(__file__)),evaluation_receipt_sha256=digest(OUT/'receipt.json')))
    sections=[];validation=[]
    for s in data['clips']:
        cid=s['id'];frames=read(OUT/cid/'frames.json')['frames'];human={f['frame_index']:f for f in labels['frames'] if f['clip_id']==cid}
        selected=set(human)|set(s['fixed_review_frames']);changes=[]
        for j in CN:
            for i in range(1,len(frames)):
                new=[frames[k]['joint_availability_v7'][str(j)]['review_available'] for k in (i-1,i)]
                old=[frames[k]['joint_review_v6_1'][str(j)]['review_available'] for k in (i-1,i)]
                if new[0]!=new[1] and new!=old:
                    selected.update((i-1,i));changes.append(dict(index=i,joint=j,available=new[1]))
            for a,b in segments(frames,'joint_availability_v7',j):
                if b-a+1<3 or frames[b]['t']-frames[a]['t']<.05-1e-5:selected.update(range(max(0,a-1),min(len(frames),b+2)))
        selected.add(len(frames)-1)
        result=render(s,frames,human,preview/cid,selected);result.update(id=cid,changed_boundaries=changes)
        validation.append(result)
        c=next(c for c in report['clips'] if c['id']==cid)
        rows=''.join(f'<tr><td>{CN[int(j)]}</td><td>{r["v6_1_available"]}</td><td>{r["v7_available"]}</td><td>{html.escape(str(r["v7_segments"]))}</td><td>{html.escape(str(r["short_strong_runs"]))}</td></tr>' for j,r in c['joints'].items())
        cards=''.join(f'<figure><img loading="lazy" src="preview/{cid}/frame-{i:03d}.jpg"><figcaption>{cid} 第 {i} 帧 · {"有人工标注" if i in human else "未标注：不能判定正确性"}</figcaption></figure>' for i in sorted(selected))
        sections.append(f'<h2>{html.escape(s["title"])}</h2><video controls preload="metadata" src="preview/{cid}/comparison.mp4"></video><p>左：原图与人工可见点十字；中：V6.1；右：V7。每段均完整保留 {len(frames)} 帧及原片段帧率，单帧无证据时不绘制对应点或相连骨段。</p><table><tr><th>关节</th><th>V6.1 展示帧数</th><th>V7 展示帧数</th><th>V7 分段（含首尾）</th><th>短片段例外</th></tr>{rows}</table><details><summary>{len(selected)} 张人工标注帧、固定帧与变更边界</summary>{cards}</details>')
    sums=''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in report['summary'].items())
    def table(rows):
        return '<table><tr><th>视频 / 帧</th><th>关节</th><th>人工</th><th>V6.1 → V7</th><th>原坐标距人工点</th><th>V7 原因</th></tr>'+''.join(
            f'<tr><td><a href="preview/{r["clip_id"]}/frame-{r["index"]:03d}.jpg">{r["clip_id"]} / {r["index"]}</a></td><td>{r["joint_name"]}</td><td>{r["human_status"]}</td><td>{r["available"]["v6_1"]} → {r["available"]["v7"]}</td><td>{"—" if r["coordinate_error_px"] is None else str(round(r["coordinate_error_px"],1))+" px"}</td><td>{html.escape(", ".join(r["reasons"]["v7"]) or "当前规则通过")}</td></tr>' for r in rows)+'</table>'
    final=report['summary']['v7'];common=report['common_visible_n'];err=report['common_visible_mean_px']
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V7 遮挡与恢复对比</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;background:#f1f2f2;color:#26333a}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbc5ca;padding:8px;text-align:left}}img,video{{width:100%;max-width:1200px}}figure{{margin:20px 0}}details{{margin:24px 0}}a{{color:#135f7a}}.note{{background:white;border-left:4px solid #b16f3d;padding:16px}}</style>
<h1>V7：遮挡与恢复的离线开发对比</h1><p class="note">18 帧、108 个关节：43 可见、53 遮挡、12 不确定。相对 V6.1 有 {report['improvements']} 个明确冲突得到改善，新增明确冲突 {report['regressions']} 个；仍有 {final['occluded_available']} 个遮挡点被展示、{final['visible_hidden']} 个可见点被隐藏。尚未接入默认工作台。</p>
<p>标注由 Boris 完成，身份为普通复核者，未验证专业教练资质。规则设计已看过这批标注，因此这是开发集回归，不是独立验证；12 个不确定点不参与二分类错误统计。人工标注保持原文件字节不变。</p>
<h2>前后比较及肩部单独改动</h2><table><tr><th>版本</th><th>遮挡却展示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但展示（不判对错）</th></tr>{sums}</table>
<p>shoulder_only 仅增加远侧肩部遮挡风险，沿用 V6.1 恢复与短片段过滤；V7 再加入躯干轮廓风险、前景头部重叠消歧和强图像证据恢复路径。预测深度和多模型一致性只是风险线索，不能证明物理遮挡或可见。</p>
<p>全部 372 帧坐标及置信度保持不变，已有肩肘腕定位修正完整保留。三个版本共同展示的 {common} 个可见点平均坐标误差均为 {err:.2f} px；此数只描述共同子集，不表示定位得到改善。</p>
<h2>剩余明确冲突</h2>{table([r for r in report['rows'] if r['remaining_conflict']])}
<h2>必须继续验证的边界</h2><p>强证据短片段例外保留了 anazo 第 60 帧、238–239 帧右腕，以及 botong 第 42 帧右肘。第 42 帧肘部人工确认可见，但单帧展示仍可能闪烁；第 60 帧未标注，238–239 帧腕部人工为不确定，不能算已确认改善。</p>
<p>恢复过早的 anazo 第 133 帧右肘现已隐藏，但新的第 135 帧和 144 帧恢复没有人工标签，不能声称已找准真实恢复时刻。远侧肩部在整段中额外隐藏的其他帧也需要独立复核。策略依赖反向跟踪和片段结束信息，仅适用于离线复盘。</p>
<details><summary>24 个改善点及全部标注明细</summary>{table(report['rows'])}</details>
{''.join(sections)}<p><a href="evaluation.json">完整统计与逐点原因</a> · <a href="human-review.json">原始人工标注</a> · <a href="manifest.json">算法与输入冻结记录</a> · <a href="validation.json">完整性与视频验证</a></p></html>'''
    (OUT/'index.html').write_text(page,encoding='utf-8')
    assert metrics(report['rows'])==report['summary']
    for path,sha in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/path)==sha,path
    for path,sha in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/path)==sha,path
    verify_prior()
    write(OUT/'validation.json',dict(status='PASS',checked_utc=now(),clips=validation,
        frame_count=sum(x['decoded_frames'] for x in validation),coordinates_and_confidences_unchanged=True,
        source_and_prior_receipts_unchanged=True,human_labels_unchanged=True,production_promoted=False,
        output_scope='Offline development comparison, not independently validated physical visibility.'))
    write(OUT/'export-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='export-receipt.json'}))
    print(OUT/'index.html');print('Validated 372 decoded frames and frozen inputs.')


if __name__=='__main__':main()
