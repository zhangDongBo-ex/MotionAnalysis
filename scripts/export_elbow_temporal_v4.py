"""Export V4 boundary experiment video, contacts, reference crops and report."""
from pathlib import Path
import sys
import subprocess
import cv2
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest
from scripts.run_elbow_temporal_v4 import OUT,OLD,REFS
from scripts.export_side_elbow_diagnosis import draw,layout
from scripts.elbow_boundary_review import verify_packet


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    verify_packet();report=read(OUT/'run.json');manifest=read(OUT/'manifest.json')
    assert digest(OUT/'manifest.json')==report['manifest_sha256']
    for name,sha in manifest['input_sha256'].items():assert digest(ROOT/name)==sha
    for name,sha in read(OUT/'output-receipt.json')['assets'].items():assert digest(OUT/name)==sha
    spec=read(ROOT/'data/qa/clear-teaching-v1/selection.json')['clips'][0]
    paths={'baseline':ROOT/'data/qa/clear-teaching-v1/results/side-arm/candidate.json',
           **{k:r/'side-arm/candidate.json' for k,r in OLD.items()},'v4':OUT/'side-arm/candidate.json'}
    frames={k:read(path)['frames'] for k,path in paths.items()}
    xy={k:np.array([f['landmarks'][14][:2] for f in ff])*[1080,1920] for k,ff in frames.items()}
    t=np.array(spec['source_times']);tr=read(OUT/'side-arm/trajectory.json');audit=read(OUT/'side-arm/audit.json')
    colors={'baseline':'#2879ac','v1':'#999999','v3':'#168561','v4':'#ad447b'}
    p=OUT/'preview';p.mkdir(exist_ok=False)
    fig,axes=plt.subplots(4,1,figsize=(13,11),layout='constrained')
    for k,color in colors.items():
        axes[0].plot(t,xy[k][:,1],label=k,color=color)
        mask=t<19.65;axes[1].plot(t[mask],xy[k][mask,1],color=color)
        if k!='baseline':
            axes[2].plot(t[1:],[s['added_step_px'] for s in tr[k]['steps']],color=color)
            axes[3].plot(t,np.linalg.norm(xy[k]-xy['baseline'],axis=1),color=color)
    axes[0].set_ylabel('Elbow Y (source px)');axes[0].legend(ncol=4)
    axes[1].set_ylabel('Y before flash');axes[2].set_ylabel('Added step (source px)');axes[3].set_ylabel('Correction (source px)')
    axes[3].set_xlabel('Published time (s); slow demonstration, not original-speed test')
    axes[2].axhline(audit['blend']['v3_max_added_step_ceiling_px'],color='black',ls='--',lw=.7)
    for ax in axes:
        ax.grid(alpha=.2)
        for i in audit['outer_image_admissions']:ax.axvline(t[i],color=colors['v4'],ls=':',alpha=.6)
    fig.suptitle('V4 outer boundaries: image-supported extension under the V3 added-step ceiling')
    fig.savefig(p/'trajectory.png',dpi=140);plt.close(fig)
    references={f['index']:f for path,_ in REFS.values() for f in read(path)['frames']}
    wanted=sorted(set(references)|{0,1,2,5,6,7,74,77,78,82,83,84,86})
    changed=set(report['clips'][0]['changed_frames']);contacts=[];cards=[]
    cap=cv2.VideoCapture(str(ROOT/spec['path']))
    writer=cv2.VideoWriter(str(p/'intermediate.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),30,(1440,670));assert writer.isOpened()
    for i in range(len(t)):
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-spec['times'][i])<.0011
        images=[im]
        for k,color in [('v1',(150,150,150)),('v3',(120,220,70)),('v4',(210,80,240))]:
            points=frames[k][i]['landmarks']
            images.append(draw(im,{j:np.array(points[j][:2])*[1080,1920] for j in range(11,17)},
                {j:points[j][3] for j in range(11,17)},color,mp_score=True))
        titles=['Raw image','V1 image selection','V3 temporal estimate','V4 outer-boundary estimate']
        footer=f'#{i} / Source {t[i]:.3f}s | Low confidence remains; no workbench promotion'
        video=layout(images,titles,[0,0,1080,1920],width=360,height=600,footer=footer)
        writer.write(cv2.cvtColor(np.array(video),cv2.COLOR_RGB2BGR))
        if i in wanted:
            name=f'frame-{i:03}.jpg';layout(images,titles,spec['crop'],width=360,height=510,footer=footer).save(p/name,quality=94)
            cards.append(f'<figure><img loading="lazy" src="{name}" alt="原图及三版比较"><figcaption>第{i}帧，{t[i]:.3f}秒。</figcaption></figure>')
        if i in changed or i-1 in changed or i+1 in changed:
            contacts.append(layout([images[0],images[2],images[3]],['Raw','V3','V4'],[300,650,900,1250],width=200,height=240,footer=f'#{i} / {t[i]:.3f}s'))
    assert not cap.read()[0];cap.release();writer.release()
    subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(p/'intermediate.mp4'),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(p/'comparison.mp4')],check=True)
    (p/'intermediate.mp4').unlink()
    sheets=[]
    for start in range(0,len(contacts),12):
        batch=contacts[start:start+12];sheet=Image.new('RGB',(1200,((len(batch)+1)//2)*310),'#17212b')
        for j,im in enumerate(batch):sheet.paste(im,((j%2)*600,(j//2)*310))
        name=f'all-changed-{start//12:02}.jpg';sheet.save(p/name,quality=94);sheets.append(name)
    human_cards=[]
    for group,(path,template) in REFS.items():
        for ref in read(path)['frames']:
            if ref['status']!='visible':continue
            i=ref['index'];x,y=ref['xy'];raw=Image.open(template.parent/ref['image']).convert('RGB')
            box=(int(x)-100,int(y)-100,int(x)+100,int(y)+100)
            canvas=Image.new('RGB',(1000,290),'#16212b');d=ImageDraw.Draw(canvas)
            for col,k in enumerate(['reference','v1','v3','v4']):
                im=raw.copy();pen=ImageDraw.Draw(im);pen.line((x-7,y,x+7,y),fill='white',width=2);pen.line((x,y-7,x,y+7),fill='white',width=2)
                title='Human reference only'
                if k!='reference':
                    px,py=xy[k][i];pen.ellipse((px-4,py-4,px+4,py+4),outline=colors[k],width=2)
                    title=f'{k}: {np.linalg.norm(xy[k][i]-ref["xy"]):.2f} px'
                canvas.paste(im.crop(box).resize((250,250)),(col*250,25));d.text((col*250+7,7),title,fill='white')
            d.text((8,277),f'#{i} / {t[i]:.3f}s | White cross: unchanged human point | {group}',fill='white')
            name=f'human-{i:03}.png';canvas.save(p/name);human_cards.append(f'<figure><img loading="lazy" src="{name}" alt="人工点与模型"><figcaption>{group}，第{i}帧。</figcaption></figure>')
    summary=[]
    for group,key,label in [('boundary13','all','新标注13张'),('boundary13','boundary','其中边界9张'),('boundary13','previous_reversal','原反向位置4张'),('previous2','all','旧标注2张，单列')]:
        s=report['references'][group]['summary'][key]
        summary.append('<tr><td>'+label+'</td>'+''.join(f'<td>{s["mean_distance_px"][k]:.2f}</td>' for k in frames)+'</tr>')
    rows=report['references']['boundary13']['frames'];outer=[r for r in rows if r['index'] in [3,4,75,76]]
    detail=''.join(f'<tr><td>{r["index"]} / {r["source_t"]:.3f}s</td><td>{r["distance_px"]["v3"]:.2f}</td><td>{r["distance_px"]["v4"]:.2f}</td></tr>' for r in outer)
    step_changes=[dict(to_frame=a['to_frame'],v4_minus_v3_added_step_px=b['added_step_px']-a['added_step_px']) for a,b in zip(tr['v3']['steps'],tr['v4']['steps'])]
    verdict=dict(status='MODEST_BOUNDARY_GAIN_UNDER_V3_GLOBAL_STEP_CEILING',production_promoted=False,
        coordinate_kind='offline_temporal_estimate',outer_image_admissions=audit['outer_image_admissions'],
        means={k:r['summary'] for k,r in report['references'].items()},
        max_added_step_px={k:v['max_added_step_px'] for k,v in tr.items()},
        strict_reversals=tr['v4']['new_reversals_strict'],step_changes_vs_v3=step_changes,
        limitations=['进入端改善大于退出端；第76帧仍偏离人工点约24.83像素。',
            '约束最大新增位移，不保证每条边的位移都比V3更小，也不等同于加速度或视觉抖动保证。',
            '第2帧为新放行但没有人工标注；不能将其图像一致性解释为定位真值。',
            '15个已知人工点来自同一局部慢动作示范，不是独立原速验证。',
            '闪白和遮挡期间原骨架错误仍然存在。'])
    write(OUT/'verdict.json',verdict)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>肘点V4：外侧进入与退出</title><style>body{max-width:1400px;margin:28px auto;padding:0 20px;background:#f3f2ef;color:#28343c;font:16px/1.8 system-ui}img,video{max-width:100%;height:auto}figure{margin:22px 0}table{border-collapse:collapse}td,th{padding:8px 16px;border:1px solid #bdc7cd}.notice{padding:16px;background:white;border-left:4px solid #99476f}summary{cursor:pointer;padding:12px}a{color:#155e86}</style><h1>肘点V4：外侧进入与退出</h1><div class="notice">本轮有小幅改善，保留V3主要效果。新标注13张平均偏差13.24→12.75像素，最大新增单帧位移2.88→2.54像素，新增局部反向仍为0。仍是离线实验，未接入工作台。</div><h2>两端分别为什么被拒绝</h2><p>进入前第2、3帧仅因腕手跨变换不一致被拒绝，肩肘符合原阈值。V4允许已有连续候选在原渐变时长0.1秒内向外延伸，每帧必须有自己的原图肘点证据；遇到其他失败立即停止，第1帧因腕手身份问题仍拒绝。</p><p>退出第76帧亮度88.03，与第75帧仅差0.047；但下一帧闪白使相邻亮度差达到94.71，触发了原先的双侧拒绝。V4只允许当前帧正常、与内侧正常邻帧亮度稳定、外侧邻帧确实过曝的例外；第77帧本身过曝且有其他错误，仍拒绝。</p><p>新放行第2、3、76帧，沿用相同滤波、渐变和相邻修正限制，并增加V3最大新增位移上限。若候选超限或产生新增反向，会缩小相对V3的改动，否则退回V3。本次完整候选已满足上限，没有触发缩小。</p><h2>人工点比较</h2><table><tr><th>范围</th><th>原结果</th><th>V1</th><th>V2</th><th>V3</th><th>V4</th></tr>'''+''.join(summary)+'''</table><p>单位为原图像素。旧两点8.10406→8.10394，实际可视为不变；中段多处差别不足0.001像素，不计作实质改善。</p><table><tr><th>外侧帧</th><th>V3偏差</th><th>V4偏差</th></tr>'''+detail+'''</table><p>进入端改善较多；退出第76帧仅改善约0.88像素，仍有24.83像素偏差，不能称为解决。第2帧没有人工参考。所有标注保持原样，开发中已见过这些标注，不能证明泛化精度。</p><h2>连续性和风险保留</h2><p>5段569帧；侧面示范改动75帧，其他475帧未变；6个已知风险帧仍保留原结果。最大新增位移上限是全片约束，不保证每条边的位移都比V3小，也不能保证没有任何视觉抖动。图中后段的大跳动是原骨架在闪白和遮挡时的错误，仍未修复。当前视频是发布帧率30fps的慢动作示范，不是60fps原速验证。</p><img src="trajectory.png" alt="四版本轨迹"><video controls preload="metadata" src="comparison.mp4"></video><details><summary>人工参考点逐帧比较</summary>'''+''.join(human_cards)+'</details><details><summary>进入、退出和风险帧</summary>'+''.join(cards)+'</details><details><summary>全部变更帧和相邻帧</summary>'+''.join(f'<img loading="lazy" src="{s}" alt="连续帧原图与V3、V4">' for s in sheets)+'</details><p><a href="../run.json">完整结果</a> · <a href="../side-arm/audit.json">边界证据与约束</a> · <a href="../verdict.json">结论和限制</a></p></html>'
    (p/'index.html').write_text(page,encoding='utf-8')
    write(p/'receipt.json',dict(run_sha256=digest(OUT/'run.json'),verdict_sha256=digest(OUT/'verdict.json'),exporter_sha256=digest(Path(__file__)),contact_frames=len(contacts),assets={f.name:digest(f) for f in p.iterdir() if f.is_file()}))
    print('Exported',p/'index.html')


if __name__=='__main__':main()
