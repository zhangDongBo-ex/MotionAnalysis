"""Export exploratory raw/baseline/candidate previews, without reference labels."""
import html
import sys
import subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import read, write, digest, verify_hashes, FREEZE

OUT = ROOT / 'data/qa/clear-teaching-v1'


def overlay(image, frame):
    result = image.copy()
    points = frame.get('landmarks')
    if not points:
        return result
    h, w = image.shape[:2]
    for ids, color in [((11, 13, 15), (0, 180, 255)), ((12, 14, 16), (255, 210, 0))]:
        xy = {i: (round(points[i][0]*w), round(points[i][1]*h)) for i in ids}
        for a, b in zip(ids, ids[1:]):
            if min(points[a][3], points[b][3]) >= .6:
                cv2.line(result, xy[a], xy[b], color, 3, cv2.LINE_AA)
        for i, label in zip(ids, ('S', 'E', 'W')):
            cv2.circle(result, xy[i], 7, color, -1 if points[i][3] >= .6 else 2, cv2.LINE_AA)
            cv2.putText(result, label + ('R' if i % 2 == 0 else 'L'),
                        (xy[i][0]+10, xy[i][1]-10), cv2.FONT_HERSHEY_SIMPLEX,
                        .65, color, 2, cv2.LINE_AA)
    return result


def panel(images, titles, width, height, footer, crop=None):
    canvas = Image.new('RGB', (width*len(images), height+60), '#161c23')
    draw = ImageDraw.Draw(canvas)
    for k, (image, title) in enumerate(zip(images, titles)):
        im = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if crop:
            im = im.crop(crop)
        im.thumbnail((width, height))
        canvas.paste(im, (k*width+(width-im.width)//2, 30+(height-im.height)//2))
        draw.text((k*width+12, 10), title, fill='white')
    draw.text((12, height+38), footer, fill='white')
    return canvas


def main():
    selection, run, review = (read(OUT / f'{n}.json') for n in ('selection', 'run', 'raw-review'))
    assert run['selection_sha256'] == digest(OUT/'selection.json')
    assert all(c['status'] != 'FAILED' for c in run['clips'])
    verify_hashes(read(FREEZE))
    output = OUT/'preview'
    output.mkdir(exist_ok=False)
    records, sections = [], []
    for spec, raw_review, summary in zip(selection['clips'], review['clips'], run['clips']):
        assert spec['id'] == raw_review['id'] == summary['id']
        folder = OUT/'results'/spec['id']
        for name in ('baseline', 'candidate'):
            assert digest(folder/f'{name}.json') == summary['artifact_sha256'][f'{name}.json']
        baseline, candidate = (read(folder/f'{n}.json')['frames'] for n in ('baseline', 'candidate'))
        usable = [sum(f['landmarks'] is not None and f['landmarks'][j][3] >= .6 for f in candidate)
                  for j in (12, 14, 16)]
        cap = cv2.VideoCapture(str(ROOT/spec['path']))
        temporary = output/f"{spec['id']}-intermediate.mp4"
        writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*'mp4v'), 30, (1080, 700))
        assert writer.isOpened()
        wanted = sorted(set(raw_review['candidate_frames'] + summary['changed_frames'] +
                            ([77, 78] if spec['id'] == 'side-arm' else list(range(24, 33)))))
        stills, rows = [], []
        for i, (a, b) in enumerate(zip(baseline, candidate)):
            ok, raw = cap.read()
            assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-a['t']) < .0001
            assert abs(a['t'] - i/30) < .0011
            images = [raw, overlay(raw, a), overlay(raw, b)]
            footer = f"Source {spec['source_times'][i]:.3f}s | Frame {i} | Published playback; camera speed unknown"
            titles = ['Raw image', 'Heavy baseline', 'Existing fusion candidate']
            rendered = panel(images, titles, 360, 640, footer)
            writer.write(cv2.cvtColor(np.array(rendered), cv2.COLOR_RGB2BGR))
            row = dict(index=i, source_time=spec['source_times'][i],
                       changed=i in summary['changed_frames'],
                       model_excluded=bool(b.get('quality', {}).get('excluded')))
            rows.append(row)
            if i in wanted:
                name = f"{spec['id']}-{i:03d}.jpg"
                panel(images, titles, 480, 600, footer, spec['crop']).save(output/name, quality=94)
                stills.append(dict(**row, image=name, raw_candidate=i in raw_review['candidate_frames']))
        assert not cap.read()[0]
        writer.release()
        cap.release()
        video = output/f"{spec['id']}.mp4"
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(temporary),
                        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', str(video)], check=True)
        temporary.unlink()
        title = '侧面手臂示范' if spec['id']=='side-arm' else '全身连贯示范'
        cards = ''.join(f'<figure><a href="{s["image"]}"><img loading="lazy" src="{s["image"]}" alt="原图、基线、融合对比"></a><figcaption>原视频 {s["source_time"]:.3f} 秒 · 第 {s["index"]} 帧 · '
                        f'{"原图初筛候选" if s["raw_candidate"] else "边界或风险帧"}'
                        f'{" · 融合有改动" if s["changed"] else ""}</figcaption></figure>' for s in stills)
        sections.append(f'<section><h2>{title}</h2><p>{html.escape(raw_review["notes"])}</p>'
                        f'<p>{spec["frame_count"]} 帧，完整骨架缺失 {summary["missing_pose_frames"]} 帧；'
                        f'融合改动 {len(summary["changed_frames"])} 帧。识别到骨架不代表定位准确。</p>'
                        f'<p>持拍侧肩 / 肘 / 腕达到模型置信度阈值的帧数：{usable[0]} / {usable[1]} / {usable[2]}。'
                        f'现有规则下肘角可计算覆盖率：基线 {summary["baseline_coverage"]:.1%} → 融合 {summary["candidate_coverage"]:.1%}；此数值不是准确率。</p>'
                        f'<p><a href="{spec["url"]}">视频来源</a> · <a href="../clips/{spec["id"]}.mp4">原始画面片段</a></p>'
                        f'<video controls preload="metadata" src="{video.name}"></video>'
                        f'<details><summary>查看关键帧对比（{len(stills)} 张）</summary>{cards}</details></section>')
        records.append(dict(id=spec['id'], frame_count=len(rows), rows=rows, stills=stills,
                            right_joint_confidence_pass_counts=usable,
                            preview=video.name, preview_sha256=digest(video)))
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>高远球素材与骨架检查</title>
<style>body{max-width:1120px;margin:32px auto;padding:0 22px;background:#f4f3ef;color:#242c35;font:16px/1.7 system-ui,sans-serif}h1{font-size:28px}h2{font-size:22px}a{color:#185a7c}section{border-top:1px solid #b8c2c8;margin-top:32px;padding-top:12px}video,img{display:block;max-width:100%;height:auto}video{width:100%;background:#161c23}figure{margin:20px 0}figcaption{font-size:14px}summary{cursor:pointer;padding:16px 0}.notice{border-left:4px solid #aa742e;padding:8px 18px;background:#fff}</style>
<h1>高远球素材与骨架检查</h1><p>左：原图 · 中：Heavy 基线 · 右：现有融合。蓝色为右肩肘腕，橙色为左肩肘腕；空心点表示模型置信度低。S / E / W 分别表示肩 / 肘 / 腕。</p>
<div class="notice">这是 AI 视觉初筛，尚无人工坐标真值。视频保留发布版本的播放节奏，拍摄帧率与慢放倍率未确认，不用于速度或动作规范评分。原始复核包和正式工作台算法均未改动。</div>
''' + ''.join(sections) + '</html>'
    (output/'index.html').write_text(page, encoding='utf-8')
    write(output/'receipt.json', dict(selection_sha256=digest(OUT/'selection.json'),
                                      run_sha256=digest(OUT/'run.json'), raw_review_sha256=digest(OUT/'raw-review.json'),
                                      status='AI_VISUAL_SCREENING_NOT_ACCURACY_VALIDATION', clips=records))


if __name__ == '__main__':
    main()
