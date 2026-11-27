"""Read-only algorithm diagnosis for the registered V4 exit; no new candidate."""
from pathlib import Path
from copy import deepcopy
import sys
import math
import html
import itertools
import numpy as np
import cv2
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest
from scripts.elbow_boundary_review import verify_packet
from scripts.elbow_candidate_temporal_v4 import extend_candidates
from scripts.elbow_candidate_temporal_v2 import smooth_candidates,RULES
from scripts.run_elbow_temporal_v2 import trajectory

OUT=ROOT/'data/qa/elbow-exit-diagnosis-v1'
V4=ROOT/'data/qa/elbow-candidate-v4'
SOURCE=ROOT/'data/qa/clear-teaching-v1'
FOLDER=SOURCE/'results/side-arm'
REF=ROOT/'data/qa/elbow-boundary-review-v1/evaluation-d687f13ed813/human-review.json'


def main():
    verify_packet()
    frozen=read(V4/'manifest.json')
    for name,sha in frozen['input_sha256'].items():assert digest(ROOT/name)==sha
    for name,sha in read(V4/'output-receipt.json')['assets'].items():assert digest(V4/name)==sha
    spec=read(SOURCE/'selection.json')['clips'][0]
    base=read(FOLDER/'candidate.json')['frames']
    v1=read(ROOT/'data/qa/elbow-candidate-v1/side-arm/candidate.json')['frames']
    final=read(V4/'side-arm/candidate.json')['frames']
    audit=read(V4/'side-arm/audit.json')
    assert audit['blend']['weight']==1.,'This decomposition requires the registered full-weight V4 proposal'
    obs={v:read(FOLDER/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']}
    qpath=ROOT/'data/qa/elbow-candidate-v1/side-arm/pixel-quality.json';quality=read(qpath)
    imagepath=ROOT/'data/qa/side-elbow-diagnosis-v1/mp-image.json'
    image=read(imagepath)['frames'];backward=read(FOLDER/'backward.json')['frames']
    labels={r['index']:r for r in read(REF)['frames']}
    paths=[Path(__file__),REF,SOURCE/'selection.json',ROOT/spec['path'],imagepath,qpath,
           FOLDER/'candidate.json',FOLDER/'backward.json',V4/'side-arm/candidate.json',V4/'side-arm/audit.json',V4/'run.json']
    paths += [FOLDER/f'rtmw-{v}.json' for v in obs]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    hashes.update(frozen['input_sha256'])
    OUT.mkdir(exist_ok=True)
    existing=list(OUT.iterdir())
    if existing:
        if {p.name for p in existing}!={'manifest.json'}:
            raise FileExistsError('Refuse to overwrite an existing diagnostic output')
        # Preserve the manifest of an interrupted pre-analysis attempt.
        (OUT/'manifest.json').rename(OUT/'manifest-incomplete-attempt.json')
    write(OUT/'manifest.json',dict(status='DIAGNOSIS_ONLY_NO_POLICY_CHANGE',frames=list(range(72,80)),input_sha256=hashes,
        known_reference_frames_in_window=[75,76],reference_scope='Same human clicks; not independent ground truth',
        counterfactual_scope='Single-frame arithmetic substitutions only; not valid replacement algorithms'))
    inputs,_=extend_candidates(base,v1,list(obs.values()),quality,1080,1920)
    proposal,replay=smooth_candidates(base,inputs,1080,1920)
    for a,b in zip(proposal,final):assert np.allclose(a['landmarks'],b['landmarks'],atol=1e-12,rtol=0)
    times=np.array([f['t'] for f in base]);bxy=np.array([f['landmarks'][14][:2] for f in base])*[1080,1920]
    fxy=np.array([f['landmarks'][14][:2] for f in final])*[1080,1920]
    raw=np.array([f['offline_elbow_temporal']['raw_image_correction_px'] for f in proposal])
    filtered=np.zeros_like(raw);fade=np.zeros(len(raw));target=np.zeros_like(raw)
    for start,end in replay['runs']:
        for j in range(start,end+1):
            neighbours=[k for k in range(start,end+1) if abs(times[k]-times[j])<=RULES['smoothing_half_window_seconds']+1e-5]
            weights=np.array([max(0,1-abs(times[k]-times[j])/(RULES['smoothing_half_window_seconds']+1/30)) for k in neighbours])
            filtered[j]=np.average(raw[neighbours],axis=0,weights=weights)
            u=min(1.,(times[j]-times[start-1])/RULES['fade_seconds'],(times[end+1]-times[j])/RULES['fade_seconds'])
            fade[j]=u*u*(3-2*u);target[j]=filtered[j]*fade[j]
    stored=np.array([f['offline_elbow_temporal']['smoothed_target_px'] for f in proposal])
    assert np.allclose(target,stored,atol=1e-10,rtol=0)
    rows=[]
    for i in range(72,80):
        admitted=proposal[i]['offline_elbow_temporal']['v1_admitted']
        points={'baseline':bxy[i],**{f'rtmw_{v}':np.array(o[i]['keypoints'][8]) for v,o in obs.items()},'v4':fxy[i]}
        missing=[]
        if image[i]['landmarks']:
            mp=image[i]['landmarks'][14]
            points['mp_image']=np.array([mp['x'],mp['y']])*[1080,1920]
        else:missing.append('mp_image')
        if backward[i]['landmarks']:
            points['mp_backward']=np.array(backward[i]['landmarks'][14][:2])*[1080,1920]
        else:missing.append('mp_backward')
        if admitted:points.update(filtered=bxy[i]+filtered[i],faded_target=bxy[i]+target[i])
        ref=labels.get(i);hxy=ref['xy'] if ref and ref['status']=='visible' else None
        row=dict(index=i,source_t=spec['source_times'][i],admitted=bool(admitted),human_xy=hxy,
            points={k:p.tolist() for k,p in points.items()},
            distance_to_human_px={k:math.dist(p,hxy) for k,p in points.items()} if hxy else {},
            raw_model_spread_px=max(math.dist(points['rtmw_'+a],points['rtmw_'+b]) for a,b in itertools.combinations(obs,2)),
            original_v1_failures=v1[i]['offline_elbow_candidate']['failures'],pixel_quality=quality[i],
            baseline_score=base[i]['landmarks'][14][3],measurement_approved=False,missing_models=missing)
        if admitted:row['stages']=dict(raw_correction_norm=float(np.linalg.norm(raw[i])),filtered_norm=float(np.linalg.norm(filtered[i])),
            fade_multiplier=float(fade[i]),faded_target_norm=float(np.linalg.norm(target[i])),final_norm=float(np.linalg.norm(fxy[i]-bxy[i])),
            projection_and_final_change_px=float(np.linalg.norm(fxy[i]-(bxy[i]+target[i]))))
        rows.append(row)
    # A deliberately local substitution exposes constraints; never a new policy.
    point76=next(r for r in rows if r['index']==76)
    ceiling=audit['blend']['v3_max_added_step_ceiling_px'];counter=[]
    for name in ['rtmw_original','filtered','faded_target']:
        ff=deepcopy(final);ff[76]['landmarks'][14][:2]=(np.array(point76['points'][name])/[1080,1920]).tolist()
        tr=trajectory(base,ff,1080,1920)
        violations=[r['to_frame'] for r in tr['steps'] if r['correction_step_px']>.5*r['baseline_step_px']+1e-5]
        counter.append(dict(substitution=name,diagnostic_only=True,distance_to_human_px=point76['distance_to_human_px'][name],
            max_added_step_px=tr['max_added_step_px'],v3_ceiling_px=ceiling,ceiling_pass=tr['max_added_step_px']<=ceiling+1e-8,
            correction_bound_violations=violations,new_reversals=tr['new_reversals_strict'],
            local_edges=[r for r in tr['steps'] if r['to_frame'] in [76,77]]))
    result=dict(status='EXIT_DIAGNOSIS_COMPLETED_NO_POLICY_CHANGE',frames=rows,counterfactuals=counter,
        exact_v4_replay_verified=True,filter_fade_recomputed=True,production_promoted=False,human_review_sha256=digest(REF),
        conclusions=['At frame76, raw original RTMW still differs from the human click by about20.74px; it cannot explain away most residual error.',
          'The fade multiplier reduces the filtered correction; the subsequent projection changes frame76 by less than0.001px.',
          'Current RTMW variants agree closely with each other but disagree with the reference; agreement is not proof of anatomical accuracy.',
          'Only frames75 and76 have existing human labels in this window; no accuracy is inferred for the other six frames.',
          'Reference ambiguity cannot be resolved from one reviewer click; labels remain unchanged.'],
        next_step='Freeze V4 as an offline comparison baseline. Prioritize independent elbow image evidence and repeat-reference uncertainty before further fade tuning.')
    write(OUT/'analysis.json',result)
    export(rows,counter,spec)
    for path,sha in hashes.items():assert digest(ROOT/path)==sha
    verify_packet()
    write(OUT/'receipt.json',dict(assets={p.name:digest(p) for p in OUT.iterdir() if p.is_file()}))
    print('Saved',OUT/'index.html')
    print('Frame76',point76)
    print('Counterfactuals',counter)


def export(rows,counter,spec):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'baseline':'#2378ae','rtmw_original':'#e8b246','filtered':'#168561','faded_target':'#976abc','v4':'#dc5685'}
    fig,axes=plt.subplots(2,1,figsize=(11,7),layout='constrained')
    normal=[r for r in rows if r['index']<=76]
    for dim,ax in enumerate(axes):
        for key,color in colors.items():ax.plot([r['source_t'] for r in normal],[r['points'][key][dim] for r in normal],marker='.',label=key,color=color)
        refs=[r for r in normal if r['human_xy']]
        ax.scatter([r['source_t'] for r in refs],[r['human_xy'][dim] for r in refs],marker='x',s=70,c='black',label='Human click')
        ax.set_ylabel(('X' if dim==0 else 'Y')+' source px');ax.grid(alpha=.2)
    axes[0].legend(ncol=3);axes[1].set_xlabel('Published time in slow demonstration (s)')
    fig.suptitle('Exit diagnosis: stage coordinates, not confidence or ground-truth accuracy')
    fig.savefig(OUT/'coordinates.png',dpi=140);plt.close(fig)
    cap=cv2.VideoCapture(str(ROOT/spec['path']));rawframes={}
    for i in range(80):
        ok,im=cap.read();assert ok
        if i>=72:
            rawframes[i]=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB));rawframes[i].save(OUT/f'raw-{i:03}.png')
    cap.release();cards=[]
    for row in rows:
        i=row['index'];raw=rawframes[i];box=(500,850,800,1150)
        canvas=Image.new('RGB',(1500,350),'#17212b');d=ImageDraw.Draw(canvas)
        for col,key in enumerate(['raw','baseline','rtmw_original','filtered','v4']):
            im=raw.copy();pen=ImageDraw.Draw(im)
            if row['human_xy']:
                x,y=row['human_xy'];pen.line((x-6,y,x+6,y),fill='white',width=2);pen.line((x,y-6,x,y+6),fill='white',width=2)
            title=key
            if key in row['points']:
                x,y=row['points'][key];pen.ellipse((x-4,y-4,x+4,y+4),outline=colors[key],width=2)
                if not(box[0]<=x<box[2] and box[1]<=y<box[3]):title+=' OUTSIDE CROP'
                if row['human_xy']:title+=f' {row["distance_to_human_px"][key]:.2f}px'
            elif key=='filtered':title+=' NOT ADMITTED'
            canvas.paste(im.crop(box),(col*300,25));d.text((col*300+5,7),title,fill='white')
        d.text((8,334),f'#{i} / {row["source_t"]:.3f}s | White cross: existing human click only when available',fill='white')
        name=f'compare-{i:03}.png';canvas.save(OUT/name)
        cards.append(f'<figure><img src="{name}" alt="原图与逐阶段肘点"><figcaption>第{i}帧，{row["source_t"]:.3f}秒。'+('有人工参考。' if row['human_xy'] else '没有人工参考，不报告定位误差。')+f' <a href="raw-{i:03}.png">查看完整原图</a></figcaption></figure>')
    reference_table='<table><tr><th>帧</th>'+''.join(f'<th>{k}</th>' for k in ['原结果','原始RTMW','仅滤波','渐出目标','V4'])+'</tr>'
    for row in rows:
        if not row['human_xy']:continue
        reference_table+=f'<tr><td>{row["index"]}</td>'+''.join(f'<td>{row["distance_to_human_px"][k]:.3f}</td>' for k in ['baseline','rtmw_original','filtered','faded_target','v4'])+'</tr>'
    reference_table+='</table>'
    cf='<table><tr><th>仅替换第76帧为</th><th>距人工点</th><th>最大新增位移</th><th>超出相邻修正约束的边</th><th>新增反向</th></tr>'
    for c in counter:cf+=f'<tr><td>{c["substitution"]}</td><td>{c["distance_to_human_px"]:.3f}</td><td>{c["max_added_step_px"]:.3f}</td><td>{html.escape(str(c["correction_bound_violations"]))}</td><td>{html.escape(str(c["new_reversals"]))}</td></tr>'
    cf+='</table>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>退出端专项诊断72–79帧</title><style>body{max-width:1500px;margin:28px auto;padding:0 20px;font:16px/1.8 system-ui;background:#f4f3ef;color:#26343b}img{max-width:100%;height:auto}figure{margin:24px 0}table{border-collapse:collapse}td,th{padding:8px 16px;border:1px solid #bdc7cd}.note{background:white;border-left:4px solid #9e7745;padding:16px}a{color:#185b83}</style><h1>退出端专项诊断：第72–79帧</h1><p class="note">结论：既有原始检测与人工参考的差异，也有渐出回退；多数残余误差无法仅靠退出约束解释。本次只诊断，V4、工作台和人工标注均未修改。</p><h2>先分开检测与融合</h2>'''+reference_table+'''<p>距离单位为原图像素。第76帧原始RTMW偏差约20.74，V4偏差24.83；直接取检测点仅减少约4.09像素，仍留下较大差异。三种RTMW输入变换的点彼此接近，不代表它们解剖定位正确。</p><p>在第76帧，滤波后的修正再乘以渐出系数约0.259，最终位移投影对渐出目标的改动不足0.001像素；V4相对V3的候选混合权重为1，未触发收缩。因此这次回退主要出现在渐出环节，而非最终上限约束。</p><h2>直接替换会发生什么</h2><p>下面只把第76帧的坐标换成某一阶段坐标，其余帧固定V4，用于说明约束冲突。这些算术反事实不是可用算法，也未作为新版本。现有最大新增位移上限约2.875像素。第76→77帧的原骨架已经跳了约440.85像素；反事实的超限主要发生在这条失真的闪白边，不能把它解释为真实人体运动。后续应把这类不可测量段与有效轨迹分开，而不是强迫正常帧向错误骨架平滑过渡。</p>'''+cf+'''<h2>参考点能支持多强的结论</h2><p>这8帧中只有第75、76帧有既有人工标注；其他帧只检查图像和模型一致性。部分画面保留教学箭头，关节中心也有图像投影歧义；单次点击没有重复标注或不确定范围，不能据此判定人工点绝对准确，也不能擅自修改它。MP单帧、反向追踪和RTMW三变换的数值均保存在分析文件中。</p><p>建议保留V4为离线对照，不继续围绕第76帧调整渐出系数。下一轮优先验证独立局部图像证据，并确认关键帧标注的不确定范围，再用独立清晰原速样本检验。当前慢动作视频不能提供原速挥拍的泛化证据。</p><img src="coordinates.png" alt="退出端各阶段坐标与人工参考"><h2>逐帧图像</h2><p>白色十字只在已有人工标注的两帧出现；彩色圆环为模型或阶段点。闪白帧原结果超出局部裁剪时标注OUTSIDE CROP，可查看完整原图。</p>'''+''.join(cards)+'<p><a href="analysis.json">全部数值与反事实约束</a> · <a href="manifest.json">冻结输入与范围</a></p></html>'
    (OUT/'index.html').write_text(page,encoding='utf-8')


if __name__=='__main__':main()
