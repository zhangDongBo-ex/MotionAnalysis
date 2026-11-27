"""Raw-video screening and frozen inference; separate from registered holdout data."""
import argparse
import sys
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_independent_validation as frozen

OUT = ROOT / 'data/qa/clear-teaching-v1'
SEARCH = ROOT / 'data/qa/clear-video-search'


def prepare():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    frozen.verify_hashes(frozen.read(frozen.FREEZE))
    if (OUT / 'selection.json').exists():
        raise ValueError('Preserve existing selection')
    specs = [
        dict(id='side-arm', source_id='BV1ST411g7sR', start_frame=513,
             end_frame_exclusive=607, crop=[0, 580, 1080, 1800],
             anchor=1.2, role='局部慢动作示范；非完整击球或真实速度验证'),
        dict(id='full-body', source_id='BV1cJ4m1J7Us', start_frame=366,
             end_frame_exclusive=417, crop=[0, 360, 1080, 1800],
             anchor=1.0, role='片尾全身连贯示范；含剪辑缩放，拍摄速度未确认'),
    ]
    for spec in specs:
        source = SEARCH / (spec['source_id'] + '.mp4')
        cap = cv2.VideoCapture(str(source))
        times, frames = [], []
        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if spec['start_frame'] <= index < spec['end_frame_exclusive']:
                times.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
                frames.append(frame)
            index += 1
        cap.release()
        assert len(frames) == spec['end_frame_exclusive'] - spec['start_frame']
        destination = OUT / 'clips' / (spec['id'] + '.mp4')
        destination.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source),
                        '-vf', f"trim=start_frame={spec['start_frame']}:end_frame={spec['end_frame_exclusive']},setpts=PTS-STARTPTS",
                        '-fps_mode', 'passthrough', '-an', '-c:v', 'libx264', '-crf', '18',
                        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)], check=True)
        cap = cv2.VideoCapture(str(destination))
        video = dict(width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), fps=cap.get(cv2.CAP_PROP_FPS))
        cut_times = []
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            cut_times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 5))
        cap.release()
        assert len(cut_times) == len(times)
        # Input timestamps are quantized to milliseconds; preserve frame order,
        # count, and timing to within that quantization, with no interpolation.
        assert np.allclose(cut_times, np.array(times) - times[0], atol=.0011)
        spec.update(path=destination.relative_to(ROOT).as_posix(),
                    source_sha256=frozen.digest(source), sha256=frozen.digest(destination),
                    source_times=times, times=cut_times, video=video,
                    source_decoded_frame_count=index, frame_count=len(frames),
                    roi=[0, 0, 1, 1], hand='right',
                    url=f"https://www.bilibili.com/video/{spec['source_id']}/")
        folder = OUT / 'raw' / spec['id']
        folder.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(frames), 24):
            sheet = Image.new('RGB', (1440, 6 * 400), '#181818')
            draw = ImageDraw.Draw(sheet)
            for local in range(start, min(start + 24, len(frames))):
                im = Image.fromarray(cv2.cvtColor(frames[local], cv2.COLOR_BGR2RGB))
                im.save(folder / f'{local:03d}.jpg', quality=96)
                im = im.crop(spec['crop'])
                im.thumbnail((360, 370))
                n = local - start
                x, y = n % 4 * 360, n // 4 * 400
                sheet.paste(im, (x + (360-im.width)//2, y+25))
                draw.text((x+5, y+5), f"#{local} source {times[local]:.3f}s", fill='white')
            sheet.save(folder / f'sheet-{start//24}.jpg', quality=92)
    frozen.write(OUT / 'selection.json', dict(
        status='RAW_SELECTED_BEFORE_INFERENCE', freeze_sha256=frozen.digest(frozen.FREEZE),
        script_sha256=frozen.digest(Path(__file__)), clips=specs,
        scope='Exploratory spatial screening. Not a registered accuracy benchmark.',
        timing='Published cadence only. No measured real-time velocity or acceleration.',
        labels=None, human_accuracy=None))


def run():
    selection = frozen.read(OUT / 'selection.json')
    assert selection['freeze_sha256'] == frozen.digest(frozen.FREEZE)
    assert selection['script_sha256'] == frozen.digest(Path(__file__))
    frozen.verify_hashes(frozen.read(frozen.FREEZE))
    if (OUT / 'run.json').exists():
        raise ValueError('Preserve existing run')
    # Reuse the frozen pipeline unchanged, directing artifacts to this experiment.
    frozen.OUT = OUT
    report = dict(selection_sha256=frozen.digest(OUT / 'selection.json'),
                  status='RUNNING', human_accuracy=None, clips=[])
    frozen.write(OUT / 'run.json', report)
    for spec in selection['clips']:
        try:
            report['clips'].append(frozen.run_clip(spec))
        except Exception as error:
            report['clips'].append(dict(id=spec['id'], status='FAILED', error=repr(error)))
        frozen.write(OUT / 'run.json', report)
    frozen.verify_hashes(frozen.read(frozen.FREEZE))
    report.update(status='FAILED' if any(c['status']=='FAILED' for c in report['clips'])
                  else 'COMPLETED_PENDING_VISUAL_REVIEW', frozen_hashes_verified=True)
    frozen.write(OUT / 'run.json', report)
    if report['status'] == 'FAILED':
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['prepare', 'run'])
    args = parser.parse_args()
    prepare() if args.command == 'prepare' else run()
