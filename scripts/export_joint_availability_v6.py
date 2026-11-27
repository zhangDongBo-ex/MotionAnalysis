"""Freeze offline short-run guard, render V5/V6.1, and audit recovery boundaries."""
from collections import Counter
from pathlib import Path
import html
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.validate_v5_occlusion import OUT as SOURCE,verify
from scripts.run_joint_availability_v6 import OUT as V6
from scripts.joint_availability_v6 import JOINT_MAP
from scripts.joint_review_stability_v6 import RULES,stable_review

OUT=ROOT/'data/qa/joint-availability-v6-1'
NAMES={11:'L shoulder',12:'R shoulder',13:'L elbow',14:'R elbow',15:'L wrist',16:'R wrist'}
CN={11:'左肩',12:'右肩',13:'左肘',14:'右肘',15:'左腕',16:'右腕'}


def segments(frames,j):
    runs=[]
    for i,f in enumerate(frames):
        r=f['joint_review_v6_1'][str(j)]
        if r['review_available']:
            if runs and i==runs[-1][1]+1 and r['segment_id']==frames[i-1]['joint_review_v6_1'][str(j)]['segment_id']:runs[-1][1]=i
            else:runs.append([i,i])
    return runs


def render(s,frames,dest,indices):
    dest.mkdir(parents=True,exist_ok=False);cap=cv2.VideoCapture(str(ROOT/s['path']))
    crop=s['preview_crop'];scale=min(384/(crop[2]-crop[0]),400/(crop[3]-crop[1]));offset=(400-(crop[2]-crop[0])*scale)/2
    def pt(p):return (offset+(p[0]*s['video']['width']-crop[0])*scale,32+(p[1]*s['video']['height']-crop[1])*scale)
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1200x560',
        '-r',str(s['video']['fps']),'-i','pipe:0','-an','-c:v','libx264','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(dest/'comparison.mp4')],stdin=subprocess.PIPE)
    cards=[]
    try:
        for i,f in enumerate(frames):
            ok,im=cap.read();assert ok
            raw=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crop)
            raw=raw.resize((round(raw.width*scale),round(raw.height*scale)))
            row=Image.new('RGB',(1200,560),'#18242d')
            for col,name in enumerate(['Raw image','V5 retained coordinates','V6.1 supported joints']):
                panel=Image.new('RGB',(400,560),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                d.text((8,8),name,fill='white');lm=f['landmarks'];mask=f['joint_review_v6_1']
                if col and lm:
                    for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16)]:
                        if col==2 and not all(mask[str(j)]['review_available'] for j in (a,b)):continue
                        d.line([pt(lm[a]),pt(lm[b])],fill='#e8b762' if col==1 else '#64d1b0',width=2)
                    for j in JOINT_MAP:
                        if col==2 and not mask[str(j)]['review_available']:continue
                        x,y=pt(lm[j]);d.ellipse((x-3,y-3,x+3,y+3),outline='white')
                d.text((8,438),f'#{i} | source {s["source_start"]+f["t"]:.3f}s',fill='white')
                if col==2:
                    for n,j in enumerate(JOINT_MAP):
                        r=mask[str(j)];state='supported' if r['review_available'] else 'confirming' if r['state']=='confirming' else 'uncertain'
                        d.text((8+(n%2)*196,460+(n//2)*24),NAMES[j]+': '+state,fill='#64d1b0' if r['review_available'] else '#e8b762')
                elif col==1:d.text((8,468),'Archived predictions; no availability approval',fill='#e8b762')
                row.paste(panel,(col*400,0))
            proc.stdin.write(np.array(row).tobytes())
            if i in indices:
                row.save(dest/f'frame-{i:03d}.jpg',quality=94);cards.append(row)
    finally:cap.release();proc.stdin.close()
    assert proc.wait()==0
    sheets=[]
    for start in range(0,len(cards),6):
        items=cards[start:start+6];sheet=Image.new('RGB',(900,len(items)*420),'#18242d')
        for n,im in enumerate(items):sheet.paste(im.resize((900,420)),(0,n*420))
        path=dest/f'contact-{start//6}.jpg';sheet.save(path,quality=93);sheets.append(path.name)
    return sheets


def main():
    data=verify()
    for p,sha in read(V6/'receipt.json')['assets'].items():assert digest(V6/p)==sha
    for p,sha in read(V6/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==sha
    OUT.mkdir(exist_ok=False)
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,scope='Development on already inspected clips; no independent accuracy claim',
        code_sha256={str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'scripts/joint_review_stability_v6.py',Path(__file__)]},
        v6_receipt_sha256=digest(V6/'receipt.json'),human_coordinates_used=False))
    preview=OUT/'preview';preview.mkdir();summaries=[];sections=[]
    for s in data['clips']:
        causal=read(V6/s['id']/'frames.json')['frames'];frames,removed=stable_review(causal)
        assert all(a['landmarks']==b['landmarks'] for a,b in zip(causal,frames))
        write(OUT/s['id']/'frames.json',dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
        transitions=[];joints={}
        for j in JOINT_MAP:
            rows=[f['joint_review_v6_1'][str(j)] for f in frames];runs=segments(frames,j)
            events=[i for i in range(1,len(rows)) if rows[i]['review_available']!=rows[i-1]['review_available']]
            transitions += [dict(index=i,joint=j,event='available' if rows[i]['review_available'] else 'exit') for i in events]
            for a,b in runs:
                assert b-a+1>=RULES['minimum_run_frames'] and frames[b]['t']-frames[a]['t']>=RULES['minimum_run_seconds']-1e-5
                assert all(x['evidence_supported'] for x in rows[a:b+1])
            joints[str(j)]=dict(available_frames=sum(r['review_available'] for r in rows),segments=runs,
                segment_source_seconds=[[round(s['source_start']+frames[a]['t'],5),round(s['source_start']+frames[b]['t'],5)] for a,b in runs],
                reasons=dict(Counter(r for x in rows for r in x['reasons'])),
                same_mask_edge_count=sum(b-a for a,b in runs),same_mask_added_step_px=0. if any(b>a for a,b in runs) else None,
                recoveries_after_loss=[i for i in events if rows[i]['review_available'] and any(x['review_available'] for x in rows[:i])],
                visibility_accuracy=None,false_unavailable_rate=None)
        inspection=sorted(set(s['fixed_review_frames'])|{k for e in transitions if e['joint'] in (14,16) for k in (e['index']-1,e['index'])}|{s['frame_count']-1})
        sheets=render(s,frames,preview/s['id'],inspection)
        summary=dict(id=s['id'],frame_count=len(frames),joints=joints,transitions=transitions,removed_short_runs=removed,
            inspection_frames=inspection,contact_sheets=sheets,coordinates_and_confidences_unchanged=True,
            displayed_cross_gap_edges=0,all_frame_coordinate_added_displacement_px=0.)
        summaries.append(summary)
        rows=''.join(f'<tr><td>{CN[j]}</td><td>{joints[str(j)]["available_frames"]} / {len(frames)}</td><td>{html.escape(str(joints[str(j)]["segments"]))}</td><td>{len(joints[str(j)]["recoveries_after_loss"])}</td></tr>' for j in JOINT_MAP)
        cards=''.join(f'<figure><img loading="lazy" src="{s["id"]}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · 原视频 {s["source_start"]+s["times"][i]:.3f} 秒</figcaption></figure>' for i in inspection)
        sections.append(f'''<section><h2>{html.escape(s['title'])}</h2><p>{s['video']['fps']:.5f} fps · {s['frame_count']} 帧 · <a href="{s['url']}">来源视频</a></p>
<video controls preload="metadata" src="{s['id']}/comparison.mp4"></video><p>左：原图；中：V5 保留坐标；右：V6.1 当前允许复核的关节。没有证据的点及相连骨段不画出，不生成替代坐标。</p>
<table><tr><th>关节</th><th>可用帧</th><th>可用分段（帧号）</th><th>退出后恢复次数</th></tr>{rows}</table>
<p>离线短段过滤：<code>{html.escape(str(removed))}</code>。表中恢复只表示通过规则，不表示已被人工确认可见。</p>
<details><summary>查看 {len(inspection)} 张固定帧与持拍侧边界对照</summary>{cards}</details></section>''')
    report=dict(status='COMPLETED_EXPERIMENTAL_REVIEW_ONLY',clips=summaries,production_promoted=False,
        coordinates_changed=False,visibility_accuracy=None,false_unavailable_rate=None,
        limitations=['Same two videos are now development samples.','Head/torso overlap is a conservative 2D risk, not physical occlusion truth.','Agreement between models does not prove correct localization.','Offline short-run filter uses future context, unlike the causal base gate.','Some arms remain unavailable through clip end; missed recovery needs human visibility review.','Original camera speed not verified; one shadow demonstration.'])
    write(OUT/'run.json',report)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>逐关节遮挡风险与恢复验证</title><style>body{max-width:1200px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}video,img{max-width:100%;height:auto}.note{background:white;padding:16px;border-left:4px solid #b16f3d}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbc5ca}code{overflow-wrap:anywhere}a{color:#135f7a}figure{margin:20px 0}section{margin:40px 0}</style>
<h1>逐关节遮挡风险与恢复验证 · V6.1 实验</h1><p class="note">两段共 372 帧；所有 V5 坐标与置信值原样保留。新增的是肩、肘、腕分别可用 / 待确认 / 不确定的状态，不是新的定位精度提升。未接入默认分析，所有统计批准仍为 false。</p>
<p>每个关节分别检查置信度、三种图像预测的一致性、预测与基线的距离。肘腕另查头部与躯干投影重叠风险，手腕另查左右关联。投影重叠只能说明风险，不能确认物理遮挡。</p>
<p>恢复要求至少 3 个连续合格帧且跨度至少 0.05 秒；60fps 通常需 4 帧。原始状态机只使用当前和过去帧，不倒填。离线复盘再过滤少于 3 帧或不足 0.05 秒的可用片段，包括片尾短段；这一显示层明确使用后续帧。</p>
<p class="note">本轮是已看过样本上的开发验证。没有真实人工可见性标注，不能报告遮挡准确率、误隐藏率或“恢复正确率”。部分非持拍臂一直未恢复，仍需核查是否过度保守；高置信和模型一致也不能证明可见。</p>
<p><a href="../../independent-v5-occlusion-v1/human-review/index.html">原有 24 帧盲标包（未改动）</a> · <a href="../run.json">完整分段、原因及恢复记录</a></p>'''+''.join(sections)+'</html>'
    (preview/'index.html').write_text(page,encoding='utf-8')
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print([(s['id'],s['removed_short_runs'],len(s['inspection_frames'])) for s in summaries])


if __name__=='__main__':main()
