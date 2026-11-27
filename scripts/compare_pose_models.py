"""Controlled inference ablation on the exact stored video bytes; no re-encoding."""
import json
import sys
import time
import hashlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mediapipe as mp
from backend import store
from backend.pose import infer_video
from backend.metrics import measure
from summarize_pose_windows import summarize


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session_id')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    session = store.session_by_id(args.session_id)
    source = store.DATA / session['id'] / 'video.mp4'
    crop = [.18, .08, .64, 1.0]  # frozen from original frames before model comparison
    variants = [('full-roi-video', 'full', crop, 'VIDEO'),
                ('heavy-full-video', 'heavy', [0, 0, 1, 1], 'VIDEO'),
                ('heavy-roi-video', 'heavy', crop, 'VIDEO'),
                ('heavy-roi-image', 'heavy', crop, 'IMAGE')]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'session_id': session['id'], 'clip': session['clip'], 'variants': variants}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for name, variant, roi, mode in variants:
        model = store.MODELS / f'pose_landmarker_{variant}.task'
        started = time.monotonic()
        frames, hz = infer_video(source, session['video'], session['clip'], roi, model, mode)
        elapsed = time.monotonic() - started
        result = {'schema_version': 1, 'job_id': name, 'created': store.now(),
                  'model': f'MediaPipe Pose Landmarker {variant.title()} / float16 / v1',
                  'model_sha256': hashlib.sha256(model.read_bytes()).hexdigest(),
                  'mediapipe_version': mp.__version__, 'metrics_version': 'image-plane-v2-quality',
                  'inference_mode': mode, 'clip': session['clip'], 'hand': session['hand'], 'roi': roi,
                  'frame_count': len(frames), 'sample_hz': hz, 'elapsed_seconds': round(elapsed, 3),
                  'frames': frames, 'metrics': measure(frames, session['video'], session['clip'], session['hand'])}
        (args.output / f'{name}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        windows = {n: summarize(result, a, b) for n, a, b in [('full', 0, 2.08333), ('preparation', .9, 1.65), ('contact_near', 1.73333, 1.9)]}
        (args.output / f'{name}-windows.json').write_text(json.dumps(windows, indent=2), encoding='utf-8')
        print(name, round(elapsed, 2), {n: (w['valid_frames'], w['excluded_frames']) for n, w in windows.items()}, flush=True)


if __name__ == '__main__':
    main()
