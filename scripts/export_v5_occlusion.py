"""All-frame previews and branch-coverage report for the frozen occlusion batch."""
import argparse
import html
import json
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_v5_occlusion import OUT, DATASET, verify
from scripts.run_independent_validation import read, write, digest


def render(s, summary, destination):
    destination.mkdir(parents=True,exist_ok=False)
    models={'baseline':read(OUT/'results'/s['id']/'candidate.json')['frames']}
    for name in ('v4','v5'):
        models[name]=read(OUT/'comparison'/s['id']/(name+'.json'))['frames']
    invalid=set(summary['invalid_frames']); fixed=set(s['fixed_review_frames'])
    changed=set(summary['changed_from_baseline']['v5'])
    low={i for i,f in enumerate(models['baseline']) if f['landmarks'] and f['landmarks'][14][3]<.6}
    boundaries=[i for i in range(1,s['frame_count']) if (i in invalid)!=((i-1) in invalid) or (i in changed)!=((i-1) in changed) or (i in low)!=((i-1) in low)]
    extra=sorted({j for i in boundaries for j in range(max(0,i-2),min(s['frame_count'],i+3))})
    inspected=sorted(fixed|set(extra)|set(range(0,s['frame_count'],12))|{s['frame_count']-1})
    crop=s['preview_crop'];scale=min(344/(crop[2]-crop[0]),440/(crop[3]-crop[1]))
    offset=(360-(crop[2]-crop[0])*scale)/2
    def point(p):return (offset+(p[0]*s['video']['width']-crop[0])*scale,32+(p[1]*s['video']['height']-crop[1])*scale)
    cap=cv2.VideoCapture(str(ROOT/s['path']))
    proc=subprocess.Popen(['ffmpeg','-v','error','-nostdin','-n','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1440x500','-r',str(s['video']['fps']),'-i','pipe:0','-an','-c:v','libx264','-crf','19',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(destination/'comparison.mp4')],stdin=subprocess.PIPE)
    cards=[]
    try:
        for i,t in enumerate(s['times']):
            ok,frame=cap.read();assert ok
            raw=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)).crop(crop)
            raw=raw.resize((round(raw.width*scale),round(raw.height*scale)))
            row=Image.new('RGB',(1440,500),'#18242d')
            for col,name in enumerate(['raw','baseline','v4','v5']):
                panel=Image.new('RGB',(360,500),'#18242d');panel.paste(raw,(round(offset),32));draw=ImageDraw.Draw(panel)
                gap=name=='v5' and i in invalid
                draw.text((8,8),{'raw':'Raw image','baseline':'Frozen baseline','v4':'V4 archived','v5':'V5 GAP' if gap else 'V5 review'}[name],fill='white')
                if name!='raw' and not gap:
                    lm=models[name][i]['landmarks']
                    if lm:
                        for a,b in [(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),(23,25),(24,26),(25,27),(26,28)]:
                            if not all(np.isfinite(lm[j][:2]).all() for j in (a,b)):continue
                            start=np.array(point(lm[a]));end=np.array(point(lm[b]));color='#edbb61' if a in (12,14) else '#61c7de'
                            if min(lm[a][3],lm[b][3])>=.6:draw.line([tuple(start),tuple(end)],fill=color,width=2)
                            else:
                                for u in np.arange(0,1,.12):draw.line([tuple(start+(end-start)*u),tuple(start+(end-start)*min(1,u+.06))],fill=color,width=2)
                        for j in (11,12,13,14,15,16):
                            x,y=point(lm[j]);draw.ellipse((x-3,y-3,x+3,y+3),outline='white',width=1)
                draw.text((8,478),f'#{i} | source {s["source_start"]+t:.3f}s'+(' | GAP' if gap else ''),fill='white')
                row.paste(panel,(col*360,0))
            proc.stdin.write(np.array(row).tobytes())
            if i in inspected:
                row.save(destination/f'frame-{i:03d}.jpg',quality=94);cards.append(row)
    finally:
        cap.release();proc.stdin.close()
    assert proc.wait()==0
    sheets=[]
    for start in range(0,len(cards),6):
        items=cards[start:start+6];sheet=Image.new('RGB',(1080,len(items)*375),'#18242d')
        for n,im in enumerate(items):sheet.paste(im.resize((1080,375)),(0,n*375))
        name=f'contact-{start//6}.jpg';sheet.save(destination/name,quality=93);sheets.append(name)
    base=models['baseline']
    potentially_hidden=[i for i in invalid if base[i]['landmarks'] and not base[i].get('quality',{}).get('excluded') and min(base[i]['landmarks'][j][3] for j in (12,14,16))>=.6]
    return dict(id=s['id'],frame_count=s['frame_count'],fixed_review_frames=s['fixed_review_frames'],
        additional_boundary_frames=extra,inspection_frames=inspected,contact_sheets=sheets,
        low_confidence_right_elbow_frames=sorted(low),
        branch_coverage=dict(low_confidence_candidate_screen=bool(low),correction=bool(changed),gap=bool(invalid),recovery=bool(summary['recovery_transitions'])),
        review_segments=summary['segments'],same_segment_edges=sum(b-a for a,b in summary['segments']),
        potentially_overconservative_hidden_frames=potentially_hidden,
        human_accuracy_px=None,false_hide_rate=None,verified_original_speed=False,
        correction_frames=sorted(changed),invalid_frames=sorted(invalid),recovery_transitions=summary['recovery_transitions'])


def main(refresh_report=False):
    data=verify();run=read(OUT/'run.json');assert run['status']=='COMPLETED_PENDING_HUMAN_REVIEW'
    for path,sha in read(OUT/'output-receipt.json')['assets'].items():assert digest(OUT/path)==sha
    dest=OUT/'preview'
    existing={}
    if refresh_report:
        old_receipt=read(dest/'receipt.json')
        assert old_receipt['dataset_sha256']==digest(DATASET) and old_receipt['run_sha256']==digest(OUT/'run.json')
        for path,sha in old_receipt['assets'].items():assert digest(dest/path)==sha
        assert old_receipt['assessment_sha256']==digest(OUT/'assessment.json')
        existing={r['id']:r for r in read(OUT/'assessment.json')['clips']}
    else:dest.mkdir(exist_ok=False)
    assessments=[];sections=[]
    for s,summary in zip(data['clips'],run['clips']):
        assert s['id']==summary['id']
        result=existing[s['id']] if refresh_report else render(s,summary,dest/s['id'])
        result['existing_pipeline_changed_frames_from_raw_pose']=summary['baseline']['changed_frames']
        assessments.append(result)
        rows=''.join(f'<tr><td>{name.upper()}</td><td>{len(summary["changed_from_baseline"][name])}</td><td>{summary["matched_max_added_step_px"][name] if result["same_segment_edges"] else "无可比较边"}</td><td>{summary["unmasked_max_added_step_px"][name]:.3f}</td><td>{len(summary["matched_new_reversals"][name]) if result["same_segment_edges"] else "无可比较边"}</td></tr>' for name in ('v4','v5'))
        cards=''.join(f'<figure><img loading="lazy" src="{s["id"]}/frame-{i:03d}.jpg"><figcaption>第 {i} 帧 · 原视频 {s["source_start"]+s["times"][i]:.3f} 秒 · '+('预先固定复核帧' if i in s['fixed_review_frames'] else '额外覆盖 / 边界检查')+'</figcaption></figure>' for i in result['inspection_frames'])
        coverage='，'.join(f'{label}：'+('已触发' if result['branch_coverage'][key] else '未触发') for key,label in [('correction','坐标修正'),('gap','轨迹断开'),('recovery','重新开放复核')])
        sections.append(f'''<section><h2>{html.escape(s['title'])}</h2><p class="note">{coverage}。重新开放复核不等于定位准确；未触发也不等于通过该项验证。</p>
<p><a href="{html.escape(s['url'])}">{html.escape(s['creator'])} · 来源视频</a> · {s['video']['width']} × {s['video']['height']} · {s['video']['fps']:.5f} fps · 原视频 {s['source_start']:.3f}–{s['source_start']+s['times'][-1]:.3f} 秒。</p>
<p>{html.escape(s['conditions'])}</p><p>{html.escape(s['speed_status'])}</p>
<video controls preload="metadata" src="{s['id']}/comparison.mp4"></video><p><a href="../clips/{s['id']}.mp4">全画面片段</a></p>
<p>可复核 {summary['review_valid_frames']} / {s['frame_count']} 帧；持拍侧肘部低置信 {len(result['low_confidence_right_elbow_frames'])} 帧；V1 候选合格 {len(summary['v1_eligible_frames'])} 帧。分段：{html.escape(str(summary['segments']))}。</p>
<p>这里的冻结基线是既有完整识别流程的输出；该流程在 V5 之前相对原始姿态改动 {len(summary['baseline']['changed_frames'])} 帧。这些既有改动不计为 V5 的新增修正，也没有本样本人工精度结论。</p>
<table><tr><th>版本</th><th>修正帧</th><th>同段最大新增位移 px</th><th>未分段最大新增位移 px</th><th>同段新增反向</th></tr>{rows}</table>
<p>同段比较共 {result['same_segment_edges']} 条相邻边；V5 相比 V4 改动 {len(summary['changed_v5_vs_v4'])} 帧。不可用原因：<code>{html.escape(json.dumps(summary['invalid_reasons'],ensure_ascii=False))}</code>。</p>
<p>有 {len(result['potentially_overconservative_hidden_frames'])} 帧通过原质量检查且持拍臂置信值达阈值，但仍不可复核。这是待检查的保守隐藏，不是已确认误隐藏率。</p>
<p>候选拒绝原因计数（同一帧可能有多项）：<code>{html.escape(json.dumps(summary['v1_rejection_counts'],ensure_ascii=False))}</code>。保留原置信度，不把没有修正解释为定位准确。</p>
<details><summary>查看 {len(result['inspection_frames'])} 张原图 / 基线 / V4 / V5 对照</summary>{cards}</details></section>''')
    write(OUT/'assessment.json',dict(status='PENDING_HUMAN_REVIEW',clips=assessments,
        production_promoted=False,accuracy_px=None,false_hide_rate=None,
        limitations=data['limits'],visual_review='Assistant qualitative inspection recorded separately in validation.json; not human annotation.'))
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V5 自遮挡新样本验证</title>
<style>body{max-width:1440px;margin:24px auto;padding:0 18px;background:#f1f2f2;color:#26333a;font:16px/1.8 system-ui}video,img{max-width:100%;height:auto}table{border-collapse:collapse}td,th{padding:8px 12px;border:1px solid #bbc5ca}.note{background:white;padding:16px;border-left:4px solid #b16f3d}h1{font-size:26px}a{color:#135f7a}figure{margin:20px 0}summary{cursor:pointer}code{overflow-wrap:anywhere}section{margin:40px 0}</style>
<h1>V5 自遮挡新样本验证</h1><p class="note">先登记两段视频与 24 张复核原图，再运行冻结模型与 V1–V5 规则。没有人工坐标，因此不报告定位精度或误隐藏率，也不接入默认分析。V5 仅调整肘部与复核分段，不改善肩、腕定位。</p>
<p>两段都是身体或头部造成的局部自遮挡，不是第三人遮挡。第一段为空挥示范，第二段为连续击球；均不能独立证明原始拍摄速度。发布帧率保留，未插帧。完整原片可见字幕，精确关节点可能受衣服和模糊影响。</p>
<p>额外诊断帧覆盖低置信进入 / 退出、修正边界和隐藏边界，单独列出，不冒充预先固定的精度评测帧。置信值重新达阈值不等于 V5 轨迹恢复。</p>
<p>当前 V5 在姿态丢失、非有限坐标、原质量检查剔除或过曝时断开复核轨迹；仅肘部低置信并不会触发断开。因此，本批次即使覆盖了低置信候选筛选，也可能没有覆盖断开后的恢复。</p>
<p><a href="../human-review/index.html">打开预先固定的 24 帧盲标包</a> · <a href="../dataset.json">登记规则</a> · <a href="../run.json">完整结果</a> · <a href="../assessment.json">待验证项</a></p>
<p>对照从左到右：原图 / 冻结基线 / V4 / V5。虚线表示低置信；V5 不可用帧不画骨架。展示裁切仅用于放大观看，不改变推理坐标。</p>'''+''.join(sections)+'</html>'
    (dest/'index.html').write_text(page,encoding='utf-8')
    write(dest/'receipt.json',dict(dataset_sha256=digest(DATASET),run_sha256=digest(OUT/'run.json'),
        exporter_sha256=digest(Path(__file__)),assessment_sha256=digest(OUT/'assessment.json'),
        assets={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file() and p!=dest/'receipt.json'}))
    print([(r['id'],r['branch_coverage'],len(r['inspection_frames'])) for r in assessments],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-report',action='store_true',help='Verify and retain rendered media; refresh explanatory report only.')
    main(parser.parse_args().refresh_report)
