"""Evaluate the two-point human packet without promoting any model or threshold."""
import argparse
from datetime import datetime
import html
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_side_elbow import OUT, SOURCE, verify_inputs
from scripts.run_independent_validation import read, write, digest


def validate(data, template):
    for key in ('schema','packet_id','joint_id','joint_name','source_url','source_sha256','selection_manifest_sha256'):
        if data.get(key) != template[key]:
            raise ValueError(f'Packet identity mismatch: {key}')
    if data.get('human_attestation') is not True or data.get('status') != 'HUMAN_REVIEWED':
        raise ValueError('Actual human review must be attested')
    reviewer = data.get('reviewer') or {}
    if not isinstance(reviewer.get('name'), str) or not reviewer['name'].strip():
        raise ValueError('Reviewer name required')
    if reviewer.get('kind') != 'human' or reviewer.get('qualification_verified') is not False:
        raise ValueError('This packet does not verify professional qualifications')
    date = datetime.fromisoformat(reviewer.get('reviewed_at', '').replace('Z', '+00:00'))
    if date.utcoffset() is None:
        raise ValueError('Review timestamp must include timezone')
    frames = data.get('frames')
    if not isinstance(frames, list) or len(frames) != len(template['frames']):
        raise ValueError('Exact registered frame set required')
    for row, expected in zip(frames, template['frames']):
        for key in ('index','source_t','image','image_sha256','width','height'):
            if row.get(key) != expected[key]:
                raise ValueError(f'Frame identity mismatch: {key}')
        status, xy = row.get('status'), row.get('xy')
        if status not in ('visible','occluded','uncertain'):
            raise ValueError('Unreviewed or unsupported status')
        if status == 'visible':
            if not isinstance(xy, list) or len(xy) != 2:
                raise ValueError('Visible point requires two coordinates')
            if any(isinstance(v, bool) or not isinstance(v, (float,int)) or not math.isfinite(v) for v in xy):
                raise ValueError('Coordinates must be finite numbers')
            if not (0 <= xy[0] < row['width'] and 0 <= xy[1] < row['height']):
                raise ValueError('Coordinates out of source bounds')
        elif xy is not None:
            raise ValueError('Unobservable point must not have guessed coordinates')


def evaluate(path):
    import numpy as np
    from PIL import Image, ImageDraw
    selection = verify_inputs()
    packet = OUT/'human-review-2'
    receipt, template, labels = read(packet/'receipt.json'), read(packet/'labels-template.json'), read(path)
    assert digest(packet/'labels-template.json') == receipt['template_sha256']
    assert digest(packet/'index.html') == receipt['html_sha256']
    assert digest(OUT/'manifest.json') == template['selection_manifest_sha256']
    spec = selection['clips'][0]
    assert spec['sha256'] == template['source_sha256']
    for f in template['frames']:
        assert digest(packet/f['image']) == f['image_sha256'] == receipt['images'][f['image']]
    validate(labels, template)
    analysis = read(OUT/'analysis.json')
    for name, expected in analysis['input_sha256'].items():
        assert digest(OUT/name) == expected
    result_paths = {name:SOURCE/'results/side-arm'/f'{name}.json'
                    for name in ('baseline','candidate','backward','rtmw-original','rtmw-padded','rtmw-flipped')}
    result_paths['mp-image'] = OUT/'mp-image.json'
    results = {name:read(p)['frames'] for name,p in result_paths.items()}
    sha = digest(path)
    output = OUT/f'human-evaluation-{sha[:12]}'
    output.mkdir(exist_ok=False)
    # Retain the user's exact file bytes, with no inferred or corrected labels.
    shutil.copy2(path, output/'human-review.json')
    assert digest(output/'human-review.json') == sha
    rows, figures = [], []
    for ref in labels['frames']:
        i = ref['index']
        row = dict(index=i, source_t=ref['source_t'], human_status=ref['status'],
                   human_xy=ref['xy'], models={})
        for name, frames in results.items():
            frame = frames[i]
            assert frame['t'] == spec['times'][i]
            score, xy, score_type, measurement_allowed = None, None, None, False
            if name.startswith('rtmw'):
                if frame['keypoints'] is not None:
                    xy = frame['keypoints'][8]
                    score = frame['scores'][8]
                score_type = 'raw_SimCC_peak_not_probability'
            elif name == 'mp-image':
                if frame['landmarks']:
                    p = frame['landmarks'][14]
                    xy = [p['x']*ref['width'],p['y']*ref['height']]
                    score = min(p['visibility'],p['presence'])
                score_type = 'min_visibility_presence'
            else:
                if frame['landmarks']:
                    p = frame['landmarks'][14]
                    xy = [p[0]*ref['width'],p[1]*ref['height']]
                    score = p[3]
                score_type = 'min_visibility_presence'
                measurement_allowed = bool(score is not None and score >= .6 and not frame.get('quality',{}).get('excluded'))
            delta = np.array(xy)-ref['xy'] if xy is not None and ref['status']=='visible' else None
            row['models'][name] = dict(xy=xy, score=score, score_type=score_type,
                distance_to_human_px=float(np.linalg.norm(delta)) if delta is not None else None,
                delta_xy_px=delta.tolist() if delta is not None else None,
                existing_pipeline_elbow_point_usable=measurement_allowed if name in ('baseline','candidate','backward') else None)
        rows.append(row)
        original = Image.open(packet/ref['image']).convert('RGB')
        center = ref['xy'] if ref['xy'] else [600,970]
        box = (max(0,int(center[0])-150),max(0,int(center[1])-150),
               min(1080,int(center[0])+150),min(1920,int(center[1])+150))
        canvas = Image.new('RGB',(1600,465),'#16212b'); draw = ImageDraw.Draw(canvas)
        for k,name in enumerate(('raw','baseline','mp-image','rtmw-original')):
            im = original.copy(); d = ImageDraw.Draw(im)
            if ref['xy']:
                x,y = ref['xy'];d.ellipse((x-8,y-8,x+8,y+8),fill='white',outline='black',width=2)
                d.line((x-13,y,x+13,y),fill='black',width=2);d.line((x,y-13,x,y+13),fill='black',width=2)
            if name != 'raw' and row['models'][name]['xy']:
                x,y = row['models'][name]['xy'];color={'baseline':'#00ccea','mp-image':'#66d885','rtmw-original':'#ed5ec6'}[name]
                d.ellipse((x-6,y-6,x+6,y+6),outline=color,width=3)
                if ref['xy']:d.line((x,y,*ref['xy']),fill=color,width=2)
            crop = im.crop(box).resize((400,400))
            canvas.paste(crop,(k*400,35))
            label = 'Human reference only' if name=='raw' else name
            distance = None if name=='raw' else row['models'][name]['distance_to_human_px']
            if distance is not None:label += f' | {distance:.1f} source px'
            draw.text((k*400+8,10),label,fill='white')
        draw.text((8,443),f'Source {ref["source_t"]:.3f}s | White cross: human point | Colored ring: prediction | No label edits',fill='white')
        image = f'comparison-{i:03d}.png';canvas.save(output/image)
        figures.append(f'<figure><img src="{image}" alt="人工点与各模型位置比较"><figcaption>原视频 {ref["source_t"]:.3f} 秒。白色十字：你的标注；彩色圈：模型。距离按原图像素计算，图片仅放大显示。</figcaption></figure>')
    summary = {}
    for name in results:
        distances = [r['models'][name]['distance_to_human_px'] for r in rows if r['models'][name]['distance_to_human_px'] is not None]
        summary[name] = dict(n=len(distances), mean_distance_px=float(np.mean(distances)) if distances else None,
                             max_distance_px=max(distances) if distances else None)
    report = dict(status='TWO_POINT_HUMAN_REFERENCE_COMPARISON', human_review_sha256=sha,
                  reviewer=labels['reviewer'], reference_type='single_reviewer_2D_clicks_no_uncertainty_radius',
                  scope='Exactly two right elbows from one slow demonstration, not a benchmark accuracy score.',
                  below_threshold_coordinates_compared_for_diagnosis=True,
                  threshold_changed=False, model_promotion=False, summary=summary, frames=rows,
                  input_sha256={str(p.relative_to(ROOT)):digest(p) for p in result_paths.values()})
    write(output/'evaluation.json',report)
    table='<table><tr><th>模型</th>'+''.join(f'<th>{r["source_t"]:.3f} 秒</th>' for r in rows)+'<th>平均偏差</th></tr>'
    for name in ('baseline','candidate','mp-image','rtmw-original','rtmw-padded','rtmw-flipped','backward'):
        fmt=lambda x: '不可比较' if x is None else f'{x:.1f} px'
        table+='<tr><td>'+html.escape(name)+'</td>'+''.join('<td>'+fmt(r['models'][name]['distance_to_human_px'])+'</td>' for r in rows)+'<td>'+fmt(summary[name]['mean_distance_px'])+'</td></tr>'
    table+='</table>'
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>两点人工复核对比</title><style>body{max-width:1400px;margin:28px auto;padding:0 18px;background:#f4f3f0;color:#27343b;font:16px/1.7 system-ui}img{max-width:100%;height:auto}figure{margin:24px 0}table{border-collapse:collapse}td,th{padding:8px 18px;border:1px solid #b8c2c8;text-align:left}.notice{border-left:4px solid #ae7836;background:white;padding:12px 16px}a{color:#185b83}</style><h1>两点人工复核对比</h1><div class="notice">参考点是你点击的位置，未做修改，也未核验教练资质。本报告比较所有模型原始肘点，包括低置信度点；正式测量门槛仍保留。两帧、单人标注，没有重复标注或不确定范围，不足以证明模型整体优劣或校准阈值。</div>'''+table+''.join(figures)+'<p><a href="evaluation.json">完整数值</a> · <a href="human-review.json">原始人工标注</a></p></html>'
    (output/'index.html').write_text(page,encoding='utf8')
    write(output/'receipt.json',dict(script_sha256=digest(Path(__file__)),
          assets={p.name:digest(p) for p in output.iterdir() if p.is_file()}))
    verify_inputs()
    print(output.resolve())
    for name, value in summary.items():print(name,value)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('labels',type=Path)
    evaluate(parser.parse_args().labels)
