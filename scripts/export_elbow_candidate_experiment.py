"""Publish spatial and temporal outcomes, including failed temporal acceptance."""
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,verify_hashes,FREEZE
from scripts.export_side_elbow_diagnosis import draw,layout
from scripts.elbow_candidate_policy import RULES

OUT=ROOT/'data/qa/elbow-candidate-v1'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=read(OUT/'run.json');manifest=read(OUT/'manifest.json')
    assert digest(OUT/'manifest.json')==report['manifest_sha256']
    assert digest(ROOT/'scripts/elbow_candidate_policy.py')==manifest['policy_sha256']
    verify_hashes(read(FREEZE))
    selection=read(ROOT/'data/qa/clear-teaching-v1/selection.json')['clips'][0]
    source=ROOT/'data/qa/clear-teaching-v1/results/side-arm'
    baseline=read(source/'candidate.json')['frames'];candidate=read(OUT/'side-arm/candidate.json')['frames']
    rtmw=read(source/'rtmw-original.json')['frames'];runs=read(OUT/'side-arm/runs.json');steps=read(OUT/'side-arm/steps.json')
    base=np.array([f['landmarks'][14][:2] for f in baseline])*[1080,1920]
    cand=np.array([f['landmarks'][14][:2] for f in candidate])*[1080,1920]
    raw=np.array([f['keypoints'][8] for f in rtmw])
    times=np.array(selection['source_times']);applied=np.array([f['offline_elbow_candidate']['applied'] for f in candidate])
    reversals=[]
    for i in range(1,len(base)-1):
        before,after=base[i]-base[i-1],base[i+1]-base[i]
        new_before,new_after=cand[i]-cand[i-1],cand[i+1]-cand[i]
        if (np.dot(before,after)>=0 and np.dot(new_before,new_after)<0
                and min(np.linalg.norm(new_before),np.linalg.norm(new_after))>=2):
            reversals.append(i)
    boundaries=[]
    for run in runs:
        if run['accepted']:
            for i in (run['start'],run['end']+1):boundaries.append(steps[i-1])
    worst=max(steps,key=lambda x:x['added_step_px'])
    verdict=dict(status='NOT_READY_FOR_WORKBENCH',reason='新增边界位移和局部反向，连续性未通过本轮视觉诊断。',
                 human_reference_count=2,known_risk_frames_all_rejected=not any(r['applied'] for r in report['known_side_view_risks']),
                 maximum_added_step=worst,boundaries=boundaries,
                 new_local_reversals=reversals,
                 reversal_definition='原轨迹相邻步向量点积非负、候选为负，且候选两步均至少2原图像素。仅作离线抖动线索，不是运动速度或准确率。',
                 candidate_coordinates_not_for_measurement=True,production_changed=False,
                 next_step='后续版本需按原轨迹局部运动量约束切换，并处理候选内部抖动；不以平均点位误差作为接入依据。')
    write(OUT/'verdict.json',verdict)
    preview=OUT/'preview';preview.mkdir(exist_ok=False)
    fig,axes=plt.subplots(4,1,figsize=(13,11),layout='constrained')
    for ax,k,name in [(axes[0],0,'Elbow X (source px)'),(axes[1],1,'Elbow Y (source px)')]:
        ax.plot(times,raw[:,k],color='#b8bcc2',label='Unconditional RTMW',lw=1)
        ax.plot(times,base[:,k],color='#1f77b4',label='Existing pipeline',lw=1.5)
        ax.plot(times,cand[:,k],color='#b73578',label='Offline selected candidate',lw=1.3)
        ax.set_ylabel(name);ax.grid(alpha=.2)
    axes[0].legend(loc='upper left',ncol=3)
    nonflash=times<=19.6
    axes[2].plot(times[nonflash],base[nonflash,1],color='#1f77b4',label='Existing')
    axes[2].plot(times[nonflash],cand[nonflash,1],color='#b73578',label='Selected')
    for i in reversals:
        if nonflash[i]:axes[2].scatter(times[i],cand[i,1],marker='x',color='#d04b27',s=45)
    axes[2].set_ylabel('Y detail before flash');axes[2].grid(alpha=.2)
    axes[3].plot(times[1:],[s['added_step_px'] for s in steps],color='#b73578')
    axes[3].axhline(0,color='black',lw=.7);axes[3].set_ylabel('Added step distance (px)')
    axes[3].set_xlabel('Published video time (s); playback rate is not camera speed')
    for ax in axes:
        for run in runs:
            if run['accepted']:ax.axvspan(times[run['start']],times[run['end']],color='#43a079',alpha=.08)
    fig.suptitle('Spatial candidates retained; temporal continuity NOT accepted')
    fig.savefig(preview/'trajectory.png',dpi=150);plt.close(fig)
    wanted=sorted(set([18,26,77,78,82,83,84,86]+[j for b in boundaries for j in (b['from_frame'],b['to_frame'])]+reversals))
    cap=cv2.VideoCapture(str(ROOT/selection['path']))
    writer=cv2.VideoWriter(str(preview/'intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1440,670))
    assert writer.isOpened();cards=[];contact=[]
    for i in range(len(candidate)):
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-baseline[i]['t'])<.0001
        mapping={11:5,12:6,13:7,14:8,15:9,16:10}
        images=[im]
        for frames,color in [(baseline,(255,210,0)),(candidate,(210,80,240))]:
            p=frames[i]['landmarks'];xy={j:np.array(p[j][:2])*[1080,1920] for j in mapping};score={j:p[j][3] for j in mapping}
            images.append(draw(im,xy,score,color,mp_score=True))
        p=rtmw[i];xy={j:np.array(p['keypoints'][k]) for j,k in mapping.items()};score={j:p['scores'][k] for j,k in mapping.items()}
        images.append(draw(im,xy,score,(90,220,100)))
        titles=['Raw image','Existing pipeline','Selected: '+('APPLIED' if applied[i] else 'RETAINED'),'Unconditional RTMW']
        footer=f'Source {times[i]:.3f}s | #{i} | Display candidate only; scores unchanged; NOT approved for workbench'
        canvas=layout(images,titles,[0,0,1080,1920],width=360,height=600,footer=footer)
        writer.write(cv2.cvtColor(np.array(canvas),cv2.COLOR_RGB2BGR))
        if i in wanted:
            name=f'frame-{i:03d}.jpg'
            layout(images,titles,selection['crop'],footer=footer).save(preview/name,quality=94)
            cards.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="原图与三条识别分支"></a><figcaption>第{i}帧 · 原视频{times[i]:.3f}秒 · {"采用图像肘点" if applied[i] else "保留原有点位"}</figcaption></figure>')
        # Every changed frame and immediate neighbour is inspectable on sheets.
        if applied[i] or (i>0 and applied[i-1]) or (i+1<len(applied) and applied[i+1]):
            pair=layout([images[1],images[2]],['Existing','Selected'],[300,650,900,1250],width=240,height=240,footer=f'#{i} source {times[i]:.3f}s')
            contact.append(pair)
    cap.release();writer.release()
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(preview/'intermediate.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(preview/'comparison.mp4')],check=True)
    (preview/'intermediate.mp4').unlink()
    sheets=[]
    for start in range(0,len(contact),12):
        batch=contact[start:start+12];sheet=Image.new('RGB',(1440,4*310),'#17212b')
        for k,im in enumerate(batch):sheet.paste(im,((k%3)*480,(k//3)*310))
        name=f'all-changed-{start//12:02d}.jpg';sheet.save(preview/name,quality=94);sheets.append(name)
    rows=''.join(f'<tr><td>{r["source_t"]:.3f}秒</td><td>{r["distance_px"]["baseline"]:.1f}px</td><td>{r["distance_px"]["selected_candidate"]:.1f}px</td></tr>' for r in report['human_reference_results'])
    boundary_rows=''.join(f'<tr><td>{r["from_frame"]} → {r["to_frame"]}</td><td>{r["baseline_step_px"]:.1f}px</td><td>{r["candidate_step_px"]:.1f}px</td><td>{r["added_step_px"]:+.1f}px</td></tr>' for r in boundaries)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>肘点候选离线验证</title><style>body{max-width:1400px;margin:30px auto;padding:0 20px;background:#f3f2ef;color:#28343c;font:16px/1.7 system-ui}video,img{max-width:100%;height:auto}figure{margin:22px 0}td,th{padding:8px 18px;border:1px solid #bdc7cd}table{border-collapse:collapse}.notice{background:white;border-left:4px solid #b36131;padding:14px}a{color:#155e86}summary{cursor:pointer;padding:12px}</style><h1>肘点候选离线验证</h1><div class="notice"><strong>结论：暂不接入工作台。</strong>两个人工点的偏差改善得以保留，已知错误替换被拒绝；候选进入、退出和内部仍有新增轨迹反向，连续性尚未通过。模型分数和0.6测量门槛未改动。</div>'''
    page+=f'<p>共5段569帧；侧面片段70/94帧采用原图RTMW右肘，其余4段475帧保持现有结果。其他关节、Z值和置信度全部保留。两个人工点已用于此前诊断，属于开发参考，不能当独立验证。</p><h2>相对人工参考点的距离</h2><table><tr><th>时刻</th><th>原有结果</th><th>候选</th></tr>{rows}</table><h2>连续性问题</h2><p>最大额外单帧位移出现在第3→4帧：2.8→16.4px，增加13.6px。按“两侧步长均至少2px”的诊断口径，新增局部反向共{len(reversals)}处：{reversals}。这些是抖动线索，不是动作速度或绝对定位误差。</p><table><tr><th>切换帧</th><th>原有步长</th><th>候选步长</th><th>增加量</th></tr>{boundary_rows}</table><img src="trajectory.png" alt="肘点轨迹和额外位移"><h2>播放对比</h2><p>左起原图、原有结果、有检查的候选、无条件RTMW。拒绝替换时保留原点位，不代表原点位一定正确。</p><video controls preload="metadata" src="comparison.mp4"></video><details><summary>人工参考帧、切换边界和失败反例</summary>'+''.join(cards)+'</details><details><summary>全部变更帧及相邻帧</summary>'+''.join(f'<img loading="lazy" src="{s}" alt="连续帧对比">' for s in sheets)+'</details><p><a href="../verdict.json">诊断结论</a> · <a href="../run.json">完整运行记录</a></p></html>'
    (preview/'index.html').write_text(page,encoding='utf8')
    write(preview/'receipt.json',dict(run_sha256=digest(OUT/'run.json'),verdict_sha256=digest(OUT/'verdict.json'),
          assets={p.name:digest(p) for p in preview.iterdir() if p.is_file()},changed_contact_frames=len(contact)))
    print('Exported; new reversal frames:',reversals)


if __name__=='__main__':main()
