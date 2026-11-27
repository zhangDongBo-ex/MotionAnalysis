import json
import os
import traceback

import mediapipe as mp

from . import store
from .metrics import measure
from .pose import infer_video

def run_job(session, job_id):
    """Runs in an isolated worker process. Job and result survive browser refresh."""
    try:
        store.update_job(job_id, 'running', 0.01)
        variant = session.get('pose_model', 'full')
        model = store.MODELS / f'pose_landmarker_{variant}.task'
        if not model.exists():
            raise RuntimeError(f'姿态模型尚未准备，请运行 python scripts/setup_model.py --variant {variant}。')
        video, clip = session['video'], session['clip']
        source = store.DATA / session['id'] / 'video.mp4'
        roi = session.get('roi') or [0.0, 0.0, 1.0, 1.0]
        frames, sample_hz = infer_video(source, video, clip, roi, model,
                                       progress=lambda value: store.update_job(job_id, 'running', value))
        result = {
            'schema_version': 1, 'job_id': job_id, 'created': store.now(),
            'model': f'MediaPipe Pose Landmarker {variant.title()} / float16 / v1',
            'pose_model': variant, 'inference_mode': 'VIDEO',
            'mediapipe_version': mp.__version__, 'metrics_version': 'image-plane-v2-quality',
            'clip': clip, 'hand': session['hand'], 'roi': roi,
            'frame_count': len(frames), 'sample_hz': sample_hz, 'frames': frames,
            'metrics': measure(frames, video, clip, session['hand']),
        }
        target = store.DATA / session['id'] / f'result-{job_id}.json'
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding='utf-8')
        os.replace(temporary, target)
        store.update_job(job_id, 'completed', 1)
    except Exception as error:
        traceback.print_exc()
        store.update_job(job_id, 'failed', error=str(error)[:500])
