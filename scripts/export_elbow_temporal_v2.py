"""Visual comparison of original, hard-selection v1, and temporal-fusion v2."""
from pathlib import Path
import subprocess
import sys
import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,verify_hashes,FREEZE
from scripts.export_side_elbow_diagnosis import draw,layout

OUT=ROOT/'data/qa/elbow-candidate-v2'


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    report=read(OUT/'run.json');manifest=read(OUT/'manifest.json')
    assert digest(OUT/'manifest.json')==report['manifest_sha256']
    for name,sha in manifest['input_sha256'].items():assert digest(ROOT/name)==sha
    assert digest(ROOT/'scripts/elbow_candidate_temporal_v2.py')==manifest['policy_sha256']
    verify_hashes(read(FREEZE))
    spec=read(ROOT/'data/qa/clear-teaching-v1/selection.json')['clips'][0]
    paths={'baseline':ROOT/'data/qa/clear-teaching-v1/results/side-arm/candidate.json',
           'v1':ROOT/'data/qa/elbow-candidate-v1/side-arm/candidate.json','v2':OUT/'side-arm/candidate.json'}
    frames={n:read(p)['frames'] for n,p in paths.items()}
    xy={n:np.array([f['landmarks'][14][:2] for f in ff])*[1080,1920] for n,ff in frames.items()}
    t=np.array(spec['source_times']);tr=read(OUT/'side-arm/trajectory.json')
    changed=report['clips'][0]['changed_frames'];selected=set(changed)
    old_runs=read(ROOT/'data/qa/elbow-candidate-v1/side-arm/runs.json')
    edges=[i for r in old_runs if r['accepted'] for i in (r['start'],r['end']+1)]
    by_index={r['to_frame']:r for r in tr['v2']['steps']}
    boundary=[dict(frame=i,source_t=float(t[i]),**{n:next(r for r in tr[n]['steps'] if r['to_frame']==i) for n in ('v1','v2')}) for i in edges]
    means={name:float(np.mean([r['distance_px'][name] for r in report['human_reference_results']])) for name in ('baseline','v1','v2')}
    result=dict(status='OFFLINE_TEMPORAL_CHECKS_PASSED_NOT_ACCURACY_VALIDATED',
                human_mean_distance_px=means,known_risks_all_retained=not any(r['applied'] for r in report['known_risks']),
                v1_max_added_step_px=tr['v1']['max_added_step_px'],v2_max_added_step_px=tr['v2']['max_added_step_px'],
                v1_new_reversals=tr['v1']['new_reversals_2px'],v2_new_reversals=tr['v2']['new_reversals_2px'],
                boundaries=boundary,coordinate_kind='temporal_fusion_estimate',production_promoted=False,
                limitations=['仅两个已知人工参考点，不能验证泛化。','V2不是原始检测点，含短窗平滑、渐变和运动约束。',
                             '拒绝片段保留原骨架，原骨架本身的错误未被修复。','只验证了相对于原轨迹的新增反向与位移约束，不能据此证明真实动作轨迹正确。'])
    write(OUT/'verdict.json',result)
    p=OUT/'preview';p.mkdir(exist_ok=False)
    fig,axes=plt.subplots(4,1,figsize=(13,11),layout='constrained')
    colors={'baseline':'#2378ae','v1':'#9aa2aa','v2':'#ac3578'}
    for name,a in xy.items():
        axes[0].plot(t,a[:,1],label=name,color=colors[name],lw=1.5)
        mask=t<19.65;axes[1].plot(t[mask],a[mask,1],label=name,color=colors[name],lw=1.5)
        if name!='baseline':axes[3].plot(t,np.linalg.norm(a-xy['baseline'],axis=1),color=colors[name],label=name)
    for name in ('v1','v2'):axes[2].plot(t[1:],[s['added_step_px'] for s in tr[name]['steps']],label=name,color=colors[name])
    axes[0].set_ylabel('Elbow Y (source px)');axes[0].legend(ncol=3)
    axes[1].set_ylabel('Y detail before flash');axes[2].set_ylabel('Added step distance (px)')
    axes[2].axhline(0,color='black',lw=.7);axes[3].set_ylabel('Correction magnitude (px)')
    axes[3].set_xlabel('Published video time (s), not verified camera speed')
    for ax in axes:
        ax.grid(alpha=.2)
        for r in old_runs:
            if r['accepted']:ax.axvspan(t[r['start']],t[r['end']],color='#42a178',alpha=.06)
    fig.suptitle('V2 temporal fusion: reduced switching steps; partial point-distance improvement retained')
    fig.savefig(p/'trajectory.png',dpi=150);plt.close(fig)
    wanted=sorted(set([18,26,77,78,82,83,84,86]+[j for i in edges for j in (i-1,i)]+tr['v1']['new_reversals_2px']))
    cap=cv2.VideoCapture(str(ROOT/spec['path']));writer=cv2.VideoWriter(str(p/'intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1440,670))
    assert writer.isOpened();cards=[];contact=[]
    for i in range(len(t)):
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-spec['times'][i])<.0001
        images=[im]
        for name,color in [('baseline',(255,210,0)),('v1',(150,150,150)),('v2',(210,80,240))]:
            pp=frames[name][i]['landmarks'];jj=range(11,17)
            images.append(draw(im,{j:np.array(pp[j][:2])*[1080,1920] for j in jj},{j:pp[j][3] for j in jj},color,mp_score=True))
        titles=['Raw image','Existing pipeline','V1 hard image selection','V2 temporal '+('FUSION' if i in selected else 'RETAINED')]
        footer=f'Source {t[i]:.3f}s | #{i} | V2 is a temporal estimate; confidence and measurement threshold unchanged'
        video=layout(images,titles,[0,0,1080,1920],width=360,height=600,footer=footer)
        writer.write(cv2.cvtColor(np.array(video),cv2.COLOR_RGB2BGR))
        if i in wanted:
            name=f'frame-{i:03d}.jpg';layout(images,titles,spec['crop'],footer=footer).save(p/name,quality=94)
            cards.append(f'<figure><a href="{name}"><img loading="lazy" src="{name}" alt="原图和三个版本"></a><figcaption>第{i}帧 · {t[i]:.3f}秒</figcaption></figure>')
        if i in selected or i-1 in selected or i+1 in selected:
            contact.append(layout(images[1:],['Original','V1','V2'],[300,650,900,1250],width=200,height=240,footer=f'#{i} / {t[i]:.3f}s'))
    assert not cap.read()[0];cap.release();writer.release()
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(p/'intermediate.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(p/'comparison.mp4')],check=True)
    (p/'intermediate.mp4').unlink()
    sheets=[]
    for start in range(0,len(contact),12):
        batch=contact[start:start+12];sheet=Image.new('RGB',(1200,6*310),'#17212b')
        for k,im in enumerate(batch):sheet.paste(im,((k%2)*600,(k//2)*310))
        name=f'all-changed-{start//12:02d}.jpg';sheet.save(p/name,quality=94);sheets.append(name)
    table='<table><tr><th>人工参考时刻</th><th>原结果</th><th>V1</th><th>V2</th></tr>'+''.join(f'<tr><td>{r["source_t"]:.3f}秒</td>'+''.join(f'<td>{r["distance_px"][n]:.1f}px</td>' for n in ('baseline','v1','v2'))+'</tr>' for r in report['human_reference_results'])+'<tr><td>平均</td>'+''.join(f'<td>{means[n]:.1f}px</td>' for n in ('baseline','v1','v2'))+'</tr></table>'
    boundaries='<table><tr><th>切换帧</th><th>原步长</th><th>V1步长</th><th>V2步长</th></tr>'+''.join(f'<tr><td>{r["frame"]-1}→{r["frame"]}</td><td>{r["v1"]["baseline_step_px"]:.2f}px</td><td>{r["v1"]["candidate_step_px"]:.2f}px</td><td>{r["v2"]["candidate_step_px"]:.2f}px</td></tr>' for r in boundary)+'</table>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>肘点时序融合 V2</title><style>body{max-width:1400px;margin:30px auto;padding:0 20px;background:#f3f2ef;color:#28343c;font:16px/1.7 system-ui}video,img{max-width:100%;height:auto}figure{margin:22px 0}table{border-collapse:collapse}td,th{padding:8px 18px;border:1px solid #bdc7cd}.notice{padding:14px;background:white;border-left:4px solid #3a8279}summary{cursor:pointer;padding:12px}a{color:#155e86}</style><h1>肘点时序融合 V2</h1><div class="notice"><strong>本组离线连续性检查通过，仍未接入工作台。</strong>最大新增单帧位移从13.6降至2.1像素，原口径下新增局部反向从8处降至0处。采用时序估计，不能解释为RTMW单帧识别准确率提升。</div><p>5段569帧；只处理V1已放行的70帧，其余点位保持原状。6个已知风险帧均保留原结果，其他关节、Z值和模型置信度不变。原骨架中的错误没有因此全部消失。</p><h2>保留了部分点位改善，也有取舍</h2>'''+table+'''<p>第一帧从V1的4.0px退至8.1px，仍优于原结果9.1px；第二帧从14.2px改善到13.5px。两点平均10.8px，优于原结果13.5px，但不如V1的9.1px。仅两个已知参考点，不能证明整体定位精度或泛化。</p><h2>切换与轨迹</h2>'''+boundaries+'''<p>对修正量做短窗口平滑和渐变，并将相邻修正量变化限制为原步长的50%。这限制新增运动，不证明原运动正确。算法使用未来帧，仅用于离线复盘。</p><img src="trajectory.png" alt="原结果、V1和V2轨迹"><h2>视频对比</h2><video controls preload="metadata" src="comparison.mp4"></video><details><summary>标注帧、切换边界与风险帧</summary>'''+''.join(cards)+'</details><details><summary>全部变更帧与相邻帧</summary>'+''.join(f'<img loading="lazy" src="{s}" alt="连续帧三版本对比">' for s in sheets)+'</details><p><a href="../run.json">运行记录</a> · <a href="../verdict.json">结论与限制</a></p></html>'
    (p/'index.html').write_text(page,encoding='utf8')
    write(p/'receipt.json',dict(run_sha256=digest(OUT/'run.json'),verdict_sha256=digest(OUT/'verdict.json'),
                              changed_contact_frames=len(contact),assets={f.name:digest(f) for f in p.iterdir() if f.is_file()}))
    print('Exported V2 comparison',means)


if __name__=='__main__':main()
