"""Render model disagreements for inspection, without treating predictions as labels."""
from pathlib import Path
import sys
import html
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_side_elbow import SOURCE, OUT, KEY_FRAMES, verify_inputs
from scripts.run_independent_validation import read, write, digest


def draw(image, xy, scores, color, *, mp_score=False):
    image = image.copy()
    for ids in ((11,13,15),(12,14,16)):
        points = {j:tuple(np.rint(xy[j]).astype(int)) for j in ids}
        for a,b in zip(ids,ids[1:]):
            cv2.line(image,points[a],points[b],color,2,cv2.LINE_AA)
        for j,label in zip(ids,('S','E','W')):
            cv2.circle(image,points[j],6,color,2 if mp_score and scores[j]<.6 else -1,cv2.LINE_AA)
            cv2.putText(image,label+('R' if j%2==0 else 'L'),
                        (points[j][0]+8,points[j][1]-8),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    return image


def layout(images, labels, box, width=420, height=600, footer=''):
    canvas=Image.new('RGB',(width*len(images),height+70),'#17212b')
    d=ImageDraw.Draw(canvas)
    for k,(im,label) in enumerate(zip(images,labels)):
        im=Image.fromarray(cv2.cvtColor(im,cv2.COLOR_BGR2RGB)).crop(box)
        im.thumbnail((width,height))
        canvas.paste(im,(k*width+(width-im.width)//2,35+(height-im.height)//2))
        d.text((k*width+8,10),label,fill='white')
    d.text((10,height+48),footer,fill='white')
    return canvas


def main():
    selection=verify_inputs(); spec=selection['clips'][0]
    analysis=read(OUT/'analysis.json')
    for name,expected in analysis['input_sha256'].items():
        assert digest(OUT/name)==expected
    output=OUT/'preview'; output.mkdir(exist_ok=False)
    modes={mode:read(OUT/f'mp-{mode}.json')['frames'] for mode in ('video','image')}
    variants={v:read(SOURCE/f'results/side-arm/rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')}
    side=[r for r in analysis['frames'] if r['clip']=='side-arm']
    # Keep the six original raw-selected frames. Add only explicitly marked
    # diagnostic extremes; they are not a representative accuracy sample.
    extra={max(side,key=lambda r:r['mp_rtmw_distance_px']['14'])['index'],
           max(side,key=lambda r:r['rtmw_transform_spread_px']['14'])['index']}
    wanted=sorted(set(KEY_FRAMES)|extra)
    mapping={11:5,12:6,13:7,14:8,15:9,16:10}
    cap=cv2.VideoCapture(str(ROOT/spec['path'])); cards=[]; records=[]
    for i in range(spec['frame_count']):
        ok,raw=cap.read(); assert ok
        if i not in wanted:
            continue
        models={}
        for mode in ('video','image'):
            p=modes[mode][i]['landmarks']; assert p is not None
            models[mode]=dict(xy={j:np.array([p[j]['x']*1080,p[j]['y']*1920]) for j in mapping},
                              score={j:min(p[j]['visibility'],p[j]['presence']) for j in mapping})
        for variant,frames in variants.items():
            p=frames[i]
            models[variant]=dict(xy={j:np.array(p['keypoints'][k]) for j,k in mapping.items()},
                                 score={j:p['scores'][k] for j,k in mapping.items()})
        rendered=[raw]+[draw(raw,models[m]['xy'],models[m]['score'],color,mp_score=m!='original')
                        for m,color in [('video',(255,210,0)),('image',(90,220,100)),('original',(210,80,240))]]
        labels=['Raw image',f"MP VIDEO | elbow {models['video']['score'][14]:.3f}",
                f"MP IMAGE | elbow {models['image']['score'][14]:.3f}",
                f"RTMW | raw peak {models['original']['score'][14]:.3f}"]
        footer=f"Source {spec['source_times'][i]:.3f}s | #{i} | Predictions only, no human reference"
        name=f'frame-{i:03d}.jpg'
        layout(rendered,labels,spec['crop'],footer=footer).save(output/name,quality=95)
        center=np.mean([models[m]['xy'][14] for m in ('video','image','original')],axis=0)
        x,y=np.rint(center).astype(int);box=(max(0,x-125),max(0,y-125),min(1080,x+125),min(1920,y+125))
        zoom=f'zoom-{i:03d}.png'
        layout(rendered,labels,box,width=400,height=400,footer=footer).save(output/zoom)
        original=f'raw-{i:03d}.png'; cv2.imwrite(str(output/original),raw)
        mp=modes['video'][i]['landmarks'][14]; r=side[i]
        heading='原图预选帧' if i in KEY_FRAMES else '事后诊断极值帧（非代表样本）'
        row=dict(index=i,source_t=spec['source_times'][i],kind=heading,image=name,zoom=zoom,raw=original,
                 models={m:dict(elbow_xy=models[m]['xy'][14].tolist(),elbow_score=float(models[m]['score'][14])) for m in models},
                 visibility=mp['visibility'],presence=mp['presence'])
        records.append(row)
        cards.append(f'<section><h2>{heading} · 原视频 {spec["source_times"][i]:.3f} 秒</h2>'
                     f'<p>MediaPipe VIDEO：visibility {mp["visibility"]:.3f} / presence {mp["presence"]:.3f}。'
                     f'肘点模型间距离 {r["mp_rtmw_distance_px"]["14"]:.1f} 像素；RTMW 三种输入变化的最大肘点距离 {r["rtmw_transform_spread_px"]["14"]:.1f} 像素。二者均不是定位误差。</p>'
                     f'<a href="{name}"><img src="{name}" alt="原图与三个模型输出"></a>'
                     f'<details><summary>肘部局部放大</summary><img src="{zoom}" alt="肘部模型预测放大"></details>'
                     f'<p><a href="{original}">打开未画骨架的原图</a></p></section>')
    cap.release()
    v=analysis['confidence']['video']['joints']['14']; im=analysis['confidence']['image']['joints']['14']
    stats=analysis['clips'][0]['stats']['selected']
    summary=(f'<p>同一视频 94 帧：VIDEO 模式肘点通过 0.6 门槛 {v["min_score_pass"]} 帧；IMAGE 模式 {im["min_score_pass"]} 帧。'
             f'VIDEO 肘点 visibility 中位数 {v["visibility"]["median"]:.3f}，presence 中位数 {v["presence"]["median"]:.3f}。</p>'
             f'<p>6 张原图预选帧：MediaPipe 与 RTMW 肘点距离中位数 {stats["mp_rtmw_distance_px"]["14"]["median"]:.1f} 像素；'
             f'RTMW 原始、加边、镜像输入的肘点最大距离，中位数 {stats["rtmw_transform_spread_px"]["14"]["median"]:.1f} 像素。</p>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>侧视肘点诊断</title>
<style>body{max-width:1500px;margin:30px auto;padding:0 22px;background:#f3f2ef;color:#27313a;font:16px/1.7 system-ui,sans-serif}h1{font-size:28px}h2{font-size:20px}a{color:#135c84}img{display:block;max-width:100%;height:auto}section{padding:16px 0;border-top:1px solid #c2c8cc}summary{cursor:pointer;padding:12px 0}.notice{padding:12px 18px;background:#fff;border-left:4px solid #a97731}</style>
<h1>侧视肘点诊断</h1><p>同一帧从左到右：原图、MediaPipe 视频跟踪、MediaPipe 单帧识别、RTMW 单帧识别。蓝 / 绿 / 紫为不同模型输出；空心点为 MediaPipe 低分点。S / E / W 是肩 / 肘 / 腕，R / L 是模型判断的右 / 左侧。</p>
<div class="notice">没有人工坐标真值。模型间一致不等于准确，RTMW 原始峰值不能和 MediaPipe 分数直接比较。展示低分点仅用于诊断，未降低测量门槛、替换坐标或修改工作台算法。IMAGE 对照同时移除了跟踪和时序平滑，不能据此单独归因某一个环节。</div>
'''+summary+''.join(cards)+'</html>'
    (output/'index.html').write_text(page,encoding='utf8')
    write(output/'receipt.json',dict(status='DIAGNOSTIC_VISUALS_NOT_HUMAN_LABELS',
          analysis_sha256=digest(OUT/'analysis.json'),html_sha256=digest(output/'index.html'),frames=records,
          asset_sha256={p.name:digest(p) for p in output.iterdir() if p.suffix in ('.jpg','.png')}))
    print('Exported',len(records),'diagnostic frames')


if __name__=='__main__':
    main()
