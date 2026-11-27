"""Export all-frame comparison video and explicit pending-human validation report."""
from pathlib import Path
import html
import json
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest
from scripts.validate_independent_v5 import OUT,DATASET,verify


def main():
    data=verify();report=read(OUT/'run.json')
    assert report['status']=='COMPLETED_PENDING_HUMAN_REVIEW'
    for name,sha in read(OUT/'output-receipt.json')['assets'].items():assert digest(OUT/name)==sha
    dest=OUT/'preview';dest.mkdir(exist_ok=False)
    s=data['clips'][0];summary=report['clips'][0]
    models={'baseline':read(OUT/'results'/s['id']/'candidate.json')['frames'],
            'v4':read(OUT/'comparison'/s['id']/'v4.json')['frames'],
            'v5':read(OUT/'comparison'/s['id']/'v5.json')['frames']}
    invalid=set(summary['invalid_frames']);fixed=set(s['fixed_review_frames'])
    # Additional boundary inspection is disclosed separately from preregistered accuracy frames.
    transitions=[i for i in range(1,s['frame_count']) if (i in invalid)!=((i-1) in invalid)]
    boundary=sorted({j for i in transitions for j in range(max(0,i-2),min(s['frame_count'],i+3))})
    inspected=sorted(fixed | set(boundary) | set(range(0,s['frame_count'],8)) | {s['frame_count']-1})
    cap=cv2.VideoCapture(str(ROOT/s['path']))
    output=dest/'comparison.mp4'
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1440x500','-r',str(s['video']['fps']),'-i','pipe:0','-an','-c:v','libx264',
        '-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(output)],stdin=subprocess.PIPE)
    cards=[]
    crop=(280,0,1152,1080);scale=440/(crop[3]-crop[1]);offset=(360-(crop[2]-crop[0])*scale)/2
    def point(p):return (offset+(p[0]*s['video']['width']-crop[0])*scale,32+(p[1]*s['video']['height']-crop[1])*scale)
    try:
        for i,t in enumerate(s['times']):
            ok,im=cap.read();assert ok
            raw=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(crop)
            raw=raw.resize((round(raw.width*scale),440))
            row=Image.new('RGB',(1440,500),'#18242d')
            for col,key in enumerate(['raw','baseline','v4','v5']):
                panel=Image.new('RGB',(360,500),'#18242d');panel.paste(raw,(round(offset),32));d=ImageDraw.Draw(panel)
                gap=key=='v5' and i in invalid
                d.text((8,8),{'raw':'Raw image','baseline':'Frozen baseline','v4':'V4 archived','v5':'V5 GAP' if gap else 'V5 review'}[key],fill='#f0c09d' if gap else 'white')
                if key!='raw' and not gap:
                    lm=models[key][i]['landmarks']
                    if lm:
                        for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]:
                            if not all(np.isfinite(lm[j][:2]).all() for j in (a,b)):continue
                            start=np.array(point(lm[a]));end=np.array(point(lm[b]));color='#edbb61' if a in (12,14) else '#61c7de'
                            if min(lm[a][3],lm[b][3])>=.6:d.line([tuple(start),tuple(end)],fill=color,width=2)
                            else:
                                for fraction in np.arange(0,1,.12):d.line([tuple(start+(end-start)*fraction),tuple(start+(end-start)*min(1,fraction+.06))],fill=color,width=2)
                        for j in (11,12,13,14,15,16):
                            x,y=point(lm[j]);d.ellipse((x-3,y-3,x+3,y+3),outline='white',width=1)
                d.text((8,478),f'#{i} / {s["source_start"]+t:.3f}s'+(' | UNAVAILABLE' if gap else ''),fill='white')
                row.paste(panel,(col*360,0))
            proc.stdin.write(np.array(row).tobytes())
            if i in inspected:
                row.save(dest/f'frame-{i:03d}.jpg',quality=94);cards.append((i,row))
    finally:
        cap.release();proc.stdin.close()
    assert proc.wait()==0
    sheets=[]
    for start in range(0,len(cards),6):
        sheet=Image.new('RGB',(1080,6*375),'#18242d')
        for j,(i,card) in enumerate(cards[start:start+6]):sheet.paste(card.resize((1080,375)),(0,j*375))
        name=f'contact-{start//6}.jpg';sheet.save(dest/name,quality=92);sheets.append(name)
    base=models['baseline'];v5=models['v5']
    withheld_good=[i for i in invalid if base[i]['landmarks'] and not base[i].get('quality',{}).get('excluded') and min(base[i]['landmarks'][j][3] for j in (12,14,16))>=.6]
    coverage=dict(correction_triggered=bool(summary['changed_from_baseline']['v5']),
                  gap_triggered=bool(invalid),recovery_triggered=bool(summary['recovery_transitions']))
    write(OUT/'assessment.json',dict(status='PENDING_HUMAN_ACCURACY_NO_PROMOTION',branch_coverage=coverage,
        unconfirmed_recovery_after_good_quality_frames=withheld_good,
        note='Passing original quality and confidence is not proof of correct localization; these are potential false hides for review, not a measured false-hide rate.',
        fixed_accuracy_frames=s['fixed_review_frames'],additional_boundary_frames=boundary,
        visually_inspected_frames_pending=inspected,
        new_source=True,verified_original_camera_speed=False,strict_side_view=False,
        no_shoulder_or_wrist_coordinate_change=True,accuracy_px=None,false_hide_rate=None,
        source_url=s['url'],source_video_sha256=s['sha256']))
    def n(value):return f'{value:.2f}'
    rows=''.join(f'<tr><td>{name.upper()}</td><td>{len(summary["changed_from_baseline"][name])}</td><td>{n(summary["matched_max_added_step_px"][name])}</td><td>{n(summary["unmasked_max_added_step_px"][name])}</td><td>{len(summary["matched_new_reversals"][name])}</td></tr>' for name in ['v4','v5'])
    frames=''.join(f'<figure><img loading="lazy" src="frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · 原视频 {s["source_start"]+s["times"][i]:.3f} 秒 · '+('预先固定复核帧' if i in fixed else '覆盖 / 边界诊断帧')+'</figcaption></figure>' for i in inspected)
    reasons=html.escape(json.dumps(summary['invalid_reasons'],ensure_ascii=False))
    coverage_note='<p class="note"><strong>本轮未触发修正、轨迹断开或恢复分支。</strong>全部肘点达到原置信阈值，策略保留基线。因此仅得到无改动的回归结果，不能据此认定 V5 改善定位，或证明遮挡后的恢复可靠。</p>' if not any(coverage.values()) else ''
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V5 新来源验证</title>
<style>body{{max-width:1440px;margin:24px auto;padding:0 18px;background:#f1f2f2;color:#26333a;font:16px/1.8 system-ui}}video,img{{max-width:100%;height:auto}}table{{border-collapse:collapse}}td,th{{padding:8px 12px;border:1px solid #bbc5ca}}.note{{background:white;padding:16px;border-left:4px solid #b16f3d}}h1{{font-size:26px}}a{{color:#135f7a}}figure{{margin:20px 0}}summary{{cursor:pointer}}code{{overflow-wrap:anywhere}}</style>
<h1>V5 新来源验证：结果与待复核项</h1>
{coverage_note}
<p class="note">新视频共 {s['frame_count']} 帧。V5 可连续复核 {summary['review_valid_frames']} 帧，不可用 {len(invalid)} 帧。肩、腕坐标和置信值保持基线。精度与误隐藏率仍待真实人工标注；本轮不接入默认分析。</p>
<p><a href="{html.escape(s['url'])}">来源：高远球位置与击球点教学</a> · 实际 {s['video']['fps']:.5f} fps · 1920 × 1080 · 原视频 {s['source_start']:.3f}–{s['source_start']+s['times'][-1]:.3f} 秒。保留发布时序，未补帧。</p>
<p>侧后方全身视角，并非严格侧面。选取连续实击段，排除之后的慢放示范；无法独立证明相机拍摄速度。新来源只提供一次动作的证据，不代表跨人群验证。衣服和快速腕部模糊仍可能限制标注。</p>
<h2>同一帧对照</h2><p>左至右：原图 / 冻结基线 / V4 存档 / V5 复核。虚线为低置信点；缺失段不画骨架、不补点。</p>
<video controls preload="metadata" src="comparison.mp4"></video><p><a href="../clips/{s['id']}.mp4">原始全画面片段</a> · <a href="../human-review/index.html">打开盲标人工复核包（10 帧，双侧肩肘腕）</a></p>
<h2>改动与连续性</h2><table><tr><th>版本</th><th>相对基线改动帧</th><th>同段最大新增位移 px</th><th>未分段最大新增位移 px</th><th>同段新增反向</th></tr>{rows}</table>
<p>V5 相比 V4 改动 {len(summary['changed_v5_vs_v4'])} 帧。可复核分段（首尾均包含）：{html.escape(str(summary['segments']))}。成功恢复次数：{len(summary['recovery_transitions'])}。</p>
<p>不可用原因计数：<code>{reasons}</code>。其中 {len(withheld_good)} 帧通过原质量检查且持拍臂三点达到原置信阈值，却仍被 V5 隐藏，需要重点核对。达阈值不证明定位正确，不能直接把这些帧计作误隐藏。</p>
<h2>尚不能给出的结论</h2><p>没有本次新视频的人工坐标，因此不报告像素精度提升、腕点身份正确率或误隐藏率。V5 是肘部修正与轨迹分段策略，本身不改肩、腕定位。本次不调整阈值，不筛掉失败帧。</p>
<p>10 张盲标原图与空白模板已在模型运行前生成；看不清的点选择“不确定”，不用猜。人工完成之前，不把 AI 图像观察当作人工认证。</p>
<details><summary>固定关键帧与额外边界诊断（{len(inspected)} 张）</summary>{frames}</details>
<p><a href="../run.json">完整数值</a> · <a href="../dataset.json">预先登记规则</a> · <a href="../assessment.json">待验证项目</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    write(dest/'receipt.json',dict(dataset_sha256=digest(DATASET),run_sha256=digest(OUT/'run.json'),
        exporter_sha256=digest(Path(__file__)),frames=inspected,contact_sheets=sheets,
        assets={p.name:digest(p) for p in dest.iterdir() if p.is_file()}))
    print('Exported',len(cards),'inspection frames;',len(withheld_good),'potentially over-conservative hidden frames',flush=True)


if __name__=='__main__':main()
