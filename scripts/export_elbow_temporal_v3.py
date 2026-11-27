"""Export a reviewable V3 experiment without altering V1/V2 or human labels."""
from pathlib import Path
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read, write, digest
from scripts.export_side_elbow_diagnosis import draw, layout
from scripts.elbow_boundary_review import verify_packet
from scripts.run_elbow_temporal_v3 import OUT, V1, V2, REFS


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    verify_packet()
    report=read(OUT/'run.json');manifest=read(OUT/'manifest.json')
    assert digest(OUT/'manifest.json')==report['manifest_sha256']
    for path,sha in manifest['input_sha256'].items():assert digest(ROOT/path)==sha
    for path,sha in read(OUT/'output-receipt.json')['assets'].items():assert digest(OUT/path)==sha
    spec=read(ROOT/'data/qa/clear-teaching-v1/selection.json')['clips'][0]
    paths={'baseline':ROOT/'data/qa/clear-teaching-v1/results/side-arm/candidate.json',
           'v1':V1/'side-arm/candidate.json','v2':V2/'side-arm/candidate.json','v3':OUT/'side-arm/candidate.json'}
    frames={k:read(p)['frames'] for k,p in paths.items()}
    xy={k:np.array([f['landmarks'][14][:2] for f in v])*[1080,1920] for k,v in frames.items()}
    t=np.array(spec['source_times']);tr=read(OUT/'side-arm/trajectory.json');audit=read(OUT/'side-arm/audit.json')
    p=OUT/'preview';p.mkdir(exist_ok=False)
    colors={'baseline':'#2378ae','v1':'#999999','v2':'#ac3578','v3':'#168561'}
    fig,axes=plt.subplots(4,1,figsize=(13,11),layout='constrained')
    for k,a in xy.items():
        axes[0].plot(t,a[:,1],label=k,color=colors[k])
        mask=t<19.65;axes[1].plot(t[mask],a[mask,1],color=colors[k])
        if k!='baseline':
            axes[2].plot(t[1:],[s['added_step_px'] for s in tr[k]['steps']],color=colors[k],label=k)
            axes[3].plot(t,np.linalg.norm(a-xy['baseline'],axis=1),color=colors[k])
    axes[0].set_ylabel('Elbow Y (source px)');axes[0].legend(ncol=4)
    axes[1].set_ylabel('Y before flash');axes[2].set_ylabel('Added step (source px)');axes[3].set_ylabel('Correction (source px)')
    axes[2].axhline(0,color='black',lw=.6)
    axes[3].set_xlabel('Published time (s), slow demonstration; not original-speed validation')
    for ax in axes:
        ax.grid(alpha=.2)
        for i in audit['additional_image_admissions']:ax.axvline(t[i],color='#168561',ls=':',alpha=.6)
    fig.suptitle('V3: isolated image-supported gaps; unchanged V2 temporal constraints')
    fig.savefig(p/'trajectory.png',dpi=140);plt.close(fig)
    refs={f['index']:f for path,_ in REFS.values() for f in read(path)['frames']}
    wanted=sorted(set(refs)|{8,12,17,21,74,77,78,82,83,84,86})
    changed=set(audit['changed_frames']);contact=[];cards=[]
    cap=cv2.VideoCapture(str(ROOT/spec['path']))
    writer=cv2.VideoWriter(str(p/'intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1800,670))
    assert writer.isOpened()
    for i in range(len(t)):
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-spec['times'][i])<.0011
        images=[im]
        for name,color in [('baseline',(255,210,0)),('v1',(150,150,150)),('v2',(210,80,240)),('v3',(120,220,70))]:
            points=frames[name][i]['landmarks']
            images.append(draw(im,{j:np.array(points[j][:2])*[1080,1920] for j in range(11,17)},
                               {j:points[j][3] for j in range(11,17)},color,mp_score=True))
        titles=['Raw image','Existing pipeline','V1 image selection','V2 temporal fusion','V3 gap evidence + fusion']
        footer=f'Source {t[i]:.3f}s | #{i} | No score promotion; V3 is offline temporal estimate'
        video=layout(images,titles,[0,0,1080,1920],width=360,height=600,footer=footer)
        writer.write(cv2.cvtColor(np.array(video),cv2.COLOR_RGB2BGR))
        if i in wanted:
            name=f'frame-{i:03}.jpg';layout(images,titles,spec['crop'],width=300,height=440,footer=footer).save(p/name,quality=94)
            cards.append(f'<figure><img loading="lazy" src="{name}" alt="原图及四版本骨架"><figcaption>第 {i} 帧，{t[i]:.3f} 秒。</figcaption></figure>')
        if i in changed or i-1 in changed or i+1 in changed:
            contact.append(layout(images[1:],['Baseline','V1','V2','V3'],[300,650,900,1250],width=180,height=240,footer=f'#{i} / {t[i]:.3f}s'))
    assert not cap.read()[0];cap.release();writer.release()
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(p/'intermediate.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(p/'comparison.mp4')],check=True)
    (p/'intermediate.mp4').unlink()
    sheets=[]
    for start in range(0,len(contact),12):
        batch=contact[start:start+12];sheet=Image.new('RGB',(1440,((len(batch)+1)//2)*310),'#17212b')
        for k,im in enumerate(batch):sheet.paste(im,((k%2)*720,(k//2)*310))
        name=f'all-changed-{start//12:02}.jpg';sheet.save(p/name,quality=94);sheets.append(name)
    # Human reference crops are separate from the clean video comparison.
    human_cards=[]
    for group,(path,template) in REFS.items():
        image_root=template.parent
        for ref in read(path)['frames']:
            if ref['status']!='visible':continue
            i=ref['index'];x,y=ref['xy'];raw=Image.open(image_root/ref['image']).convert('RGB')
            box=(int(x)-100,int(y)-100,int(x)+100,int(y)+100)
            canvas=Image.new('RGB',(1250,290),'#16212b');d=ImageDraw.Draw(canvas)
            for col,name in enumerate(['reference',*frames]):
                image=raw.copy();pen=ImageDraw.Draw(image)
                pen.line((x-7,y,x+7,y),fill='white',width=2);pen.line((x,y-7,x,y+7),fill='white',width=2)
                title='Human reference only'
                if name!='reference':
                    px,py=xy[name][i];pen.ellipse((px-4,py-4,px+4,py+4),outline=colors[name],width=2)
                    title=f'{name}: {np.linalg.norm(xy[name][i]-ref["xy"]):.2f} px'
                canvas.paste(image.crop(box).resize((250,250)),(col*250,25));d.text((col*250+7,7),title,fill='white')
            d.text((8,277),f'#{i} / {t[i]:.3f}s | White cross: unchanged human reference | {group}',fill='white')
            name=f'human-{i:03}.png';canvas.save(p/name)
            human_cards.append(f'<figure><img loading="lazy" src="{name}" alt="人工点和四版本肘点"><figcaption>{group}，第 {i} 帧；距离按原图像素计算。</figcaption></figure>')
    summary_rows=[]
    for group,key,label in [('boundary13','all','新标注 13 张'),('boundary13','boundary','其中边界 9 张'),('boundary13','previous_reversal','原反向位置 4 张'),('previous2','all','旧标注 2 张（单列）')]:
        s=report['references'][group]['summary'][key]
        summary_rows.append('<tr><td>'+label+'</td>'+''.join(f'<td>{s["mean_distance_px"][k]:.2f}</td>' for k in frames)+'</tr>')
    gains=report['references']['boundary13']['summary']['all']['v3_vs']
    perframe=[dict(index=r['index'],v3_minus_v2_px=r['distance_px']['v3']-r['distance_px']['v2']) for r in report['references']['boundary13']['frames']]
    result=dict(status='OFFLINE_LOCALIZATION_GAIN_WITH_SMALL_STEP_INCREASE',
        production_promoted=False,coordinate_kind='temporal_fusion_estimate',
        changed_admission_mask=[10,19],temporal_constraints_unchanged=True,
        max_added_step_px={k:tr[k]['max_added_step_px'] for k in tr},
        strict_new_reversals={k:tr[k]['new_reversals_strict'] for k in tr},
        human_summary={k:r['summary'] for k,r in report['references'].items()},perframe_v3_vs_v2=perframe,
        remaining_limitations=['第3、76帧仍原样保留；外侧进入和闪白前退出未解决。',
            'V3最大新增单帧位移比V2增大，不能宣称没有任何新增运动。',
            '这15个人工点是开发中已见过的单人标注，非独立测试集。',
            '当前样本是局部慢动作教学示范，不能验证60fps原速快速挥拍。'])
    write(OUT/'verdict.json',result)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>肘点 V3：缺口证据与边界复核</title><style>body{max-width:1500px;margin:28px auto;padding:0 20px;background:#f3f2ef;color:#28343c;font:16px/1.8 system-ui}video,img{max-width:100%;height:auto}figure{margin:22px 0}table{border-collapse:collapse}td,th{padding:8px 16px;border:1px solid #bdc7cd}.notice{padding:16px;background:white;border-left:4px solid #32826d}summary{cursor:pointer;padding:12px}a{color:#155e86}</style><h1>肘点 V3：补上有图像支持的短缺口</h1><div class="notice">本轮定位改善，仍只用于离线实验。新标注 13 张平均偏差从 V2 的 15.20 降至 V3 的 13.24 像素。最大新增单帧位移从 2.13 升至 2.88 像素，仍低于 V1 的 13.60；新增局部反向为 0。</div><h2>为什么之前被拉回原位置</h2><p>第10、19帧原先仅因“跨变换关节点不一致”被拒绝，超限点分别是腕点和手部根点；肩肘本身通过相同阈值。这导致连续候选被切成三段。V2将缺口修正置零，并对两侧做渐变和相邻位移投影，因此边界处的有效修正也被压小。</p><p>例如第4帧：V1修正约14.25像素，滤波与渐变后目标约3.51像素，投影后仅约1.38像素。外侧第3帧仍被拒绝，所以V3不会彻底解决这个进入边界。</p><h2>本次只改变缺口放行规则</h2><p>只有原V1两侧已通过的单帧缺口、唯一失败项为跨变换差异、且肩肘均满足原阈值时，才重新采用当前原图的RTMW肘点作为输入。腕手身份、图像强度、几何和曝光等其他检查保留。最终仍经过完全相同的V2时序估计，不是直接检测点，也不是简单插值补点。</p><p>5段共569帧：侧面示范72帧受影响，比V2多第10、19两帧；其余475帧未变。6个已知风险帧仍保留原骨架，原有定位错误尚未解决。</p><h2>与人工标注对比</h2><table><tr><th>范围</th><th>原结果</th><th>V1</th><th>V2</th><th>V3</th></tr>'''+''.join(summary_rows)+'''</table><p>单位：原图像素，越低越接近人工点。新标注中V3相对原结果11张更近、2张不变；相对V1有6张更近、5张更远、2张不变。总平均略低于V1，不能据此断言全面优于V1。已知单人标注用于开发比较，无重复标注或不确定范围，不能证明泛化精度。</p><h2>连续性与实际视频</h2><p>所有相邻修正变化仍不超过原轨迹步长的50%，没有检测到新增反向。最大新增位移上升了约0.75像素，因此没有将本轮描述为完全不增加运动。当前视频是发布帧率30fps的慢动作示范，不是60fps原速验证。</p><img src="trajectory.png" alt="四版本轨迹与新增位移"><video controls preload="metadata" src="comparison.mp4"></video><details><summary>15个人工参考点逐帧对比</summary>'''+''.join(human_cards)+'</details><details><summary>切换、参考点及风险帧</summary>'+''.join(cards)+'</details><details><summary>全部变更帧和邻接帧</summary>'+''.join(f'<img loading="lazy" src="{s}" alt="连续帧四版比较">' for s in sheets)+'</details><p><a href="../run.json">运行与逐点数据</a> · <a href="../v2-boundary-diagnosis.json">边界压缩诊断</a> · <a href="../verdict.json">结论与限制</a></p></html>'
    (p/'index.html').write_text(page,encoding='utf-8')
    write(p/'receipt.json',dict(run_sha256=digest(OUT/'run.json'),verdict_sha256=digest(OUT/'verdict.json'),
        exporter_sha256=digest(Path(__file__)),contact_frames=len(contact),
        assets={f.name:digest(f) for f in p.iterdir() if f.is_file()}))
    print('Exported',p/'index.html')


if __name__=='__main__':main()
