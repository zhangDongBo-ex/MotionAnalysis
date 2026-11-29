"""Prepare raw frames, then freeze AI references before running the production model.

prepare SOURCE --source-url URL --title TITLE --start-frame 0 --end-frame 60
run  (only after visually annotating ai-reference.json; never writes human review)
"""
import argparse
import hashlib
import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import DIRECTORY, JOINTS, SCHEMA, validate_frames


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def now():
    return datetime.now(timezone.utc).isoformat()


def prepare(args):
    import cv2
    out = ROOT / DIRECTORY
    if out.exists():
        raise ValueError('Validation directory already exists; refusing to overwrite it')
    out.mkdir()
    subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(args.source),
                    '-vf', f'trim=start_frame={args.start_frame}:end_frame={args.end_frame},setpts=PTS-STARTPTS',
                    '-fps_mode', 'passthrough', '-an', '-c:v', 'libx264', '-crf', '18',
                    '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out / 'video.mp4')], check=True)
    capture = cv2.VideoCapture(str(out / 'video.mp4'))
    w, h, fps = int(capture.get(3)), int(capture.get(4)), capture.get(5)
    n = args.end_frame - args.start_frame
    indices = [i * n // 15 for i in range(15)]
    frames, count = [], 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        t = round(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, 5)
        if count in indices:
            cv2.imwrite(str(out / f'frame-{count:03d}.png'), image)
            frames.append({'index': count, 't': t, 'source_t': round(t + args.start_frame / fps, 5),
                           'confirmed': False, 'note': '', 'joints': {key: {
                               'status': 'unreviewed', 'xy': None, 'uncertainty_px': None} for key in JOINTS}})
        count += 1
    capture.release()
    if count != n or len(frames) != 15:
        raise ValueError('Decoded frame count does not match selection')
    source_capture = cv2.VideoCapture(str(args.source))
    source_times = []
    while True:
        ok, _ = source_capture.read()
        if not ok:
            break
        source_times.append(round(source_capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, 5))
    source_capture.release()
    for frame in frames:
        frame['source_t'] = source_times[args.start_frame + frame['index']]
    seed = {'schema': SCHEMA, 'kind': 'ai', 'human_attestation': False, 'created_at': now(),
            'prior_model_exposure': False, 'source_sha256': sha(out / 'video.mp4'), 'hand': 'right',
            'source': {'url': args.source_url, 'title': args.title, 'download_sha256': sha(args.source),
                       'start_frame': args.start_frame, 'end_frame_exclusive': args.end_frame},
            'video': {'width': w, 'height': h, 'fps': fps, 'frame_count': n, 'duration': n / fps},
            'selection': {'method': '15 uniformly spaced frames selected before inference',
                          'description': '新示范者视频的开头一次完整挥拍；推理前固定 15 个等间隔样本，包含引拍、挥拍与随挥。发布视频含慢动作，不用于速度验证。'},
            'crop': [0, 240, min(w, 660), min(h, 1000)], 'frames': frames}
    write(out / 'ai-reference.json', seed)
    print(f'Prepared {count} frames, {len(frames)} raw reference images at {out}', flush=True)


def run(directory=None):
    from backend.pose import infer_video
    from backend.metrics import measure
    out = Path(directory) if directory is not None else ROOT / DIRECTORY
    if (out / 'result.json').exists() or (out / 'receipt.json').exists():
        raise ValueError('A frozen run already exists; refusing to overwrite it')
    seed_path = out / 'ai-reference.json'
    seed = json.loads(seed_path.read_text(encoding='utf-8'))
    validate_frames(seed['frames'], seed)
    if any(p['status'] == 'unreviewed' for f in seed['frames'] for p in f['joints'].values()):
        raise ValueError('Complete AI visual references before inference')
    if any(f['confirmed'] for f in seed['frames']) or seed['human_attestation'] or seed['kind'] != 'ai':
        raise ValueError('Preparation must never assert human confirmation')
    video = seed['video']; model = ROOT / 'models/pose_landmarker_full.task'
    clip = {'start': 0, 'end': video.get('timestamps', [(video['frame_count'] - 1) / video['fps']])[-1], 'anchor': 1.1}
    freeze = {'frozen_at': now(), 'ai_reference_sha256': sha(seed_path),
              'source_sha256': sha(out / 'video.mp4'), 'model_sha256': sha(model),
              'model': 'MediaPipe Pose Landmarker Full / float16 / v1',
              'code_sha256': {str(p.relative_to(ROOT)).replace('\\', '/'): sha(p) for p in
                              [Path(__file__).resolve(), ROOT / 'backend/pose.py', ROOT / 'backend/metrics.py', ROOT / 'backend/quality.py']},
              'versions': {name: importlib.metadata.version(name) for name in ('mediapipe', 'numpy', 'opencv-contrib-python')},
              'parameters': {'roi': [0, 0, 1, 1], 'hand': 'right', 'clip': clip, 'visibility_threshold': .6}}
    write(out / 'freeze.json', freeze)
    frames, sample_hz = infer_video(out / 'video.mp4', video, clip, [0, 0, 1, 1], model)
    metrics = measure(frames, video, clip, 'right')
    if len(frames) != video['frame_count']:
        raise ValueError('Inference must cover every selected video frame')
    rows = []
    for frame, measurement in zip(frames, metrics['series']):
        points = {}
        for name, idx in zip(JOINTS, (12, 14, 16)):
            p = frame['landmarks'][idx] if frame['landmarks'] else None
            points[name] = {'xy': [p[0] * video['width'], p[1] * video['height']] if p else None,
                            'confidence': p[3] if p else None,
                            'usable': p is not None and p[3] >= .6 and 0 <= p[0] < 1 and 0 <= p[1] < 1}
        # Also reject out-of-image points for this validation summary.
        valid_angle = measurement['elbow'] if all(p['usable'] for p in points.values()) else None
        rows.append({**frame, 'joints': points, 'angle': valid_angle})
    if sha(seed_path) != freeze['ai_reference_sha256'] or sha(out / 'video.mp4') != freeze['source_sha256']:
        raise ValueError('Inputs changed during inference')
    write(out / 'result.json', {**freeze, 'completed_at': now(), 'sample_hz': sample_hz,
                              'metrics': metrics, 'frames': rows, 'measurement_approved': False})
    write(out / 'receipt.json', {'assets': {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}})
    print(f'Completed {len(rows)} frames; usable angles {sum(f["angle"] is not None for f in rows)}; AI references remain unconfirmed', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare'); prep.add_argument('source', type=Path)
    prep.add_argument('--source-url', required=True); prep.add_argument('--title', required=True)
    prep.add_argument('--start-frame', type=int, required=True); prep.add_argument('--end-frame', type=int, required=True)
    sub.add_parser('run')
    args = parser.parse_args()
    prepare(args) if args.action == 'prepare' else run()
