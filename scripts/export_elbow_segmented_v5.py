"""Explicit gaps in offline V5 preview; preserve raw all-edge comparison."""
from pathlib import Path
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_elbow_segmented_v5 import OUT,V4,REFS
from scripts.run_independent_validation import read,write,digest
from scripts.elbow_boundary_review import verify_packet
from scripts.export_side_elbow_diagnosis import draw,layout


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    verify_packet();r=read(OUT/'run.json')
    for name,sha in read(OUT/'receipt.json')['assets'].items():assert digest(OUT/name)==sha
    for name,sha in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/name)==sha
    spec=read(ROOT/'data/qa/clear-teaching-v1/selection.json')['clips'][0]
    old=read(V4/'side-arm/candidate.json')['frames'];new=read(OUT/'side-arm/candidate.json')['frames']
    mask=np.array([f['offline_elbow_segment_v5']['review_valid'] for f in new]);t=np.array(spec['source_times'])
    a=np.array([f['landmarks'][14][:2] for f in old])*[1080,1920]
    b=np.array([f['landmarks'][14][:2] for f in new])*[1080,1920]
    shown=b.copy();shown[~mask]=np.nan
    tr=read(OUT/'side-arm/trajectory.json');p=OUT/'preview';p.mkdir(exist_ok=False)
    fig,axes=plt.subplots(3,1,figsize=(13,9),layout='constrained')
    axes[0].plot(t,a[:,1],label='V4 archived',color='#999999')
    axes[0].plot(t,b[:,1],label='V5 archived',color='#d794bc',ls=':')
    axes[0].plot(t,shown[:,1],label='V5 review: gaps explicit',color='#16785b',lw=2)
    axes[0].legend(ncol=3);axes[0].set_ylabel('Elbow Y (source px)')
    zoom=(np.arange(len(t))>=69)&mask
    axes[1].plot(t[zoom],a[zoom,1],label='V4',color='#999999',marker='.')
    axes[1].plot(t[zoom],b[zoom,1],label='V5',color='#16785b',marker='.')
    axes[1].set_ylabel('Exit Y before flash');axes[1].legend()
    for name,color in [('v4','#999999'),('v5','#16785b')]:
        shared={s['to_frame']:s['added_step_px'] for s in tr[name]['steps']}
        values=np.array([shared.get(i,np.nan) for i in range(1,len(t))])
        axes[2].plot(t[1:],values,label=name+' SAME review edges',color=color)
    axes[2].set_ylabel('Added step (source px)');axes[2].set_xlabel('Published time in slow demonstration (s)');axes[2].legend()
    for ax in axes:
        ax.grid(alpha=.2)
    for ax in [axes[0],axes[2]]:ax.axvspan(t[77],t[-1],color='#d9a468',alpha=.2)
    fig.suptitle('V5 observation gaps: missing review coordinates, raw coordinates retained')
    fig.savefig(p/'trajectory.png',dpi=140);plt.close(fig)
    selected=set(range(69,94));cards=[];contacts=[]
    cap=cv2.VideoCapture(str(ROOT/spec['path']))
    writer=cv2.VideoWriter(str(p/'intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1080,670));assert writer.isOpened()
    for i in range(len(t)):
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-spec['times'][i])<.0011
        def overlay(frames,color):
            points=frames[i]['landmarks']
            return draw(im,{j:np.array(points[j][:2])*[1080,1920] for j in range(11,17)},
                {j:points[j][3] for j in range(11,17)},color,mp_score=True)
        images=[im,overlay(old,(150,150,150)),overlay(new,(120,220,70)) if mask[i] else im.copy()]
        state=new[i]['offline_elbow_segment_v5']
        label='V5 review estimate' if mask[i] else 'V5 GAP: '+','.join(state['reasons'])
        titles=['Raw image','V4 archived skeleton',label]
        footer=f'#{i} / {t[i]:.3f}s | No measurement approval | '+('review segment' if mask[i] else 'Skeleton hidden as unavailable; raw coordinates retained')
        video=layout(images,titles,[0,0,1080,1920],width=360,height=600,footer=footer)
        writer.write(cv2.cvtColor(np.array(video),cv2.COLOR_RGB2BGR))
        if i in selected:
            name=f'frame-{i:03}.jpg';layout(images,titles,spec['crop'],width=400,height=500,footer=footer).save(p/name,quality=94)
            cards.append(f'<figure><img loading="lazy" src="{name}" alt="原图、V4存档与V5复核视图"><figcaption>第{i}帧，{t[i]:.3f}秒；'+('可连续复核，但未批准测量。' if mask[i] else '轨迹不可用，缺失未补点。')+'</figcaption></figure>')
            contacts.append(layout(images,['Raw','V4 archived','V5 review' if mask[i] else 'V5 GAP'],[300,650,900,1250],width=200,height=240,footer=f'#{i} / {t[i]:.3f}s'))
    assert not cap.read()[0];cap.release();writer.release()
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(p/'intermediate.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(p/'comparison.mp4')],check=True)
    (p/'intermediate.mp4').unlink();sheets=[]
    for start in range(0,len(contacts),12):
        batch=contacts[start:start+12];sheet=Image.new('RGB',(1200,((len(batch)+1)//2)*310),'#17212b')
        for k,im in enumerate(batch):sheet.paste(im,((k%2)*600,(k//2)*310))
        name=f'contact-{start//12}.jpg';sheet.save(p/name,quality=94);sheets.append(name)
    human_cards=[]
    path,template=REFS['boundary13']
    for ref in read(path)['frames']:
        if ref['index'] not in [75,76]:continue
        i=ref['index'];x,y=ref['xy'];raw=Image.open(template.parent/ref['image']).convert('RGB')
        canvas=Image.new('RGB',(900,350),'#17212b');d=ImageDraw.Draw(canvas)
        for k,name in enumerate(['reference','v4','v5']):
            im=raw.copy();pen=ImageDraw.Draw(im);pen.line((x-6,y,x+6,y),fill='white',width=2);pen.line((x,y-6,x,y+6),fill='white',width=2)
            title='Human reference only'
            if name!='reference':
                xy=(a if name=='v4' else b)[i];px,py=xy;pen.ellipse((px-4,py-4,px+4,py+4),outline='#aaaaaa' if name=='v4' else '#26b887',width=2)
                title=f'{name}: {np.linalg.norm(xy-ref["xy"]):.2f}px'
            canvas.paste(im.crop((int(x)-150,int(y)-150,int(x)+150,int(y)+150)),(k*300,25));d.text((k*300+8,7),title,fill='white')
        d.text((8,333),f'#{i} / {t[i]:.3f}s | White cross: unchanged human reference',fill='white')
        name=f'human-{i:03}.png';canvas.save(p/name);human_cards.append(f'<img src="{name}" alt="人工参考与V4、V5肘点">')
    rows=[]
    for group,key,title in [('boundary13','all','新标注13张'),('boundary13','boundary','边界9张'),('previous2','all','旧标注2张')]:
        s=r['references'][group]['summary'][key]
        rows.append(f'<tr><td>{title}</td><td>{s["n"]}</td><td>{s["mean_distance_px"]["v4"]:.2f}</td><td>{s["mean_distance_px"]["v5"]:.2f}</td></tr>')
    coverage=''.join(f'<tr><td>{c["id"]}</td><td>{c["frame_count"]}</td><td>{c["review_valid_frames"]}</td><td>{len(c["changed_from_v4"])}</td><td>{c["invalid_frames"]}</td></tr>' for c in r['clips'])
    verdict=dict(status='OFFLINE_GAP_SEGMENTATION_WITH_MODEST_EXIT_GAIN',production_promoted=False,
        coordinate_changes_side_frames=r['clips'][0]['changed_from_v4'],side_review_gap=[77,93],
        matched_mask_comparison=tr['v5']['max_added_step_px'],v4_same_mask_max_added_step_px=tr['v4']['max_added_step_px'],
        raw_v5_all_edges_max_added_step_px=tr['v5']['raw_all_edges']['max_added_step_px'],
        limitations=['Gap segmentation is not detector repair; all invalid raw coordinates preserved.',
            'Review-valid is not measurement-approved; confidence thresholds unchanged.',
            'Reacquisition can suppress recoverable frames; side frame92 alone is insufficient for the3-frame rule.',
            'Known single-person slow-demonstration labels do not establish independent accuracy.'])
    write(OUT/'verdict.json',verdict)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>V5：闪白与失效轨迹分段</title><style>body{max-width:1400px;margin:28px auto;padding:0 20px;background:#f3f2ef;color:#28343c;font:16px/1.8 system-ui}img,video{max-width:100%;height:auto}figure{margin:22px 0}table{border-collapse:collapse}td,th{padding:8px 16px;border:1px solid #bdc7cd}.note{padding:16px;background:white;border-left:4px solid #32826d}summary{cursor:pointer;padding:12px}a{color:#155e86}</style><h1>V5：把不可用轨迹明确断开</h1><p class="note">第76帧偏差24.83→22.57像素。仅第70–76帧坐标改变，V4中段和旧两点保留。第77帧起缺失的是复核轨迹，原始坐标仍存档；这不是修好了闪白内的骨架，也未接入工作台。</p><h2>什么被分开</h2><p>依据原曝光阈值、已有质量排除和姿态缺失划分不可用区间。恢复需要连续3帧图像证据；离线确认后从这3帧中的第一帧重新开始，但不跨缺口连接。第77–78帧闪白，之后肩肘关联未恢复稳定；第92帧只有单帧通过，故第77–93帧仍标为不可用。此规则可能保守地隐藏已经部分恢复的帧。</p><p>正常段的边缘不再向不可用帧强制渐出归零。段内保留原相邻修正约束、图像筛选和空间检查，新增位移上限取V4在同一段的值。没有增加图像候选，也没有提高置信度。可连续复核不等于可用于角度或腕高测量。</p><h2>比较口径必须相同</h2><table><tr><th>统计口径</th><th>V4最大新增位移</th><th>V5最大新增位移</th></tr><tr><td>同一复核段的76条边</td><td>2.54px</td><td>2.54px</td></tr><tr><td>保留原始坐标，强行跨失效段</td><td>2.54px</td><td>5.09px</td></tr></table><p>同一段内新增局部反向均为0。第二行保留了未分段数值，明确显示跨闪白边仍有问题；分段本身不能被算成检测精度提升。图中复核轨迹在缺口处断开，不插值、不补点。</p><h2>已有人工点对比</h2><table><tr><th>范围</th><th>共同点数</th><th>V4</th><th>V5</th></tr>'''+''.join(rows)+'''</table><p>单位为原图像素，15个既有参考点没有因分段而减少。第75帧16.65→16.18，第76帧24.83→22.57；第76帧仍有较大定位偏差，原始检测本身与人工参考也有差异。本轮只处理失效轨迹的连接方式。</p>'''+''.join(human_cards)+'''<h2>覆盖率和控制片段</h2><table><tr><th>片段</th><th>总帧</th><th>可连续复核帧</th><th>相对V4改坐标</th><th>不可用帧</th></tr>'''+coverage+'''</table><p>共569帧，其中550帧保留复核轨迹。其他4段的475帧坐标全部不变，但famly-50已有质量排除触发第91–92帧的复核缺口，因此不能声称所有控制片段的显示都完全不变。</p><img src="trajectory.png" alt="原始坐标与分段后的轨迹"><video controls preload="metadata" src="comparison.mp4"></video><details><summary>退出、闪白及恢复观察帧</summary>'''+''.join(cards)+'</details><details><summary>完整连续图集69–93帧</summary>'+''.join(f'<img loading="lazy" src="{s}" alt="原图与V4、V5复核视图">' for s in sheets)+'</details><p><a href="../run.json">完整数值与覆盖率</a> · <a href="../side-arm/trajectory.json">同口径及未分段数值</a> · <a href="../side-arm/audit.json">分段与约束记录</a></p></html>'
    (p/'index.html').write_text(page,encoding='utf-8')
    write(p/'receipt.json',dict(run_sha256=digest(OUT/'run.json'),verdict_sha256=digest(OUT/'verdict.json'),exporter_sha256=digest(Path(__file__)),contact_frames=len(contacts),assets={f.name:digest(f) for f in p.iterdir() if f.is_file()}))
    print('Exported',p/'index.html')


if __name__=='__main__':main()
