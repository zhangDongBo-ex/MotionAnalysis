"""Rebuild a local V5 preview from the public teaching source, without human labels."""
import argparse
import importlib.metadata
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import run_independent_validation as pipeline
from scripts.elbow_candidate_policy import select_candidates
from scripts.elbow_candidate_temporal_v4 import fuse_candidates as fuse_v4
from scripts.elbow_candidate_segmented_v5 import fuse_candidates as fuse_v5
from scripts.run_elbow_candidate_experiment import quality

DESTINATION = ROOT / 'data/qa/elbow-v5-rebuilt'
SOURCE_URL = 'https://www.bilibili.com/video/BV1ST411g7sR/'


def inspect_video(path):
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f'Cannot decode video: {path}')
        video = {
            'width': int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': capture.get(cv2.CAP_PROP_FPS),
        }
        times = []
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            times.append(round(capture.get(cv2.CAP_PROP_POS_MSEC) / 1000, 5))
        if not times or video['fps'] <= 0:
            raise ValueError('Video contains no usable frames')
        return video, times
    finally:
        capture.release()


def build(source, staging):
    import numpy as np

    source_video, source_times = inspect_video(source)
    source_times = source_times[513:607]
    if len(source_times) != 94:
        raise ValueError('The teaching source must contain frames 513 through 606')
    clip_path = staging / 'video.mp4'
    subprocess.run([
        'ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source),
        '-vf', 'trim=start_frame=513:end_frame=607,setpts=PTS-STARTPTS',
        '-fps_mode', 'passthrough', '-an', '-c:v', 'libx264', '-crf', '18',
        '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(clip_path),
    ], check=True)
    video, times = inspect_video(clip_path)
    if len(times) != 94 or not np.allclose(times, np.array(source_times) - source_times[0], atol=.0011):
        raise ValueError('Clipping changed the selected frame count or timestamps')
    source_hash = pipeline.digest(clip_path)
    spec = {
        'id': 'side-arm', 'path': clip_path.relative_to(ROOT).as_posix(),
        'sha256': source_hash, 'video': video, 'times': times,
        'roi': [0, 0, 1, 1], 'hand': 'right', 'anchor': 1.2,
    }
    code_paths = [
        Path(__file__), ROOT / 'scripts/run_independent_validation.py',
        ROOT / 'scripts/run_elbow_candidate_experiment.py',
        ROOT / 'scripts/inspect_rtmw_candidates.py',
        *sorted((ROOT / 'backend').glob('*.py')),
        *sorted((ROOT / 'scripts').glob('elbow_candidate*.py')),
    ]
    model_paths = [ROOT / 'models/pose_landmarker_heavy.task', ROOT / 'models/rtmw-x-384.onnx']
    manifest = {
        'schema': 'motion-rebuilt-elbow-v5-v1', 'created_at': pipeline.now(),
        'source_url': SOURCE_URL, 'source_download_sha256': pipeline.digest(source),
        'source_video': source_video, 'source_frames': [513, 607],
        'source_times': source_times, 'video_sha256': source_hash,
        'code_sha256': {p.relative_to(ROOT).as_posix(): pipeline.digest(p) for p in code_paths},
        'model_sha256': {p.relative_to(ROOT).as_posix(): pipeline.digest(p) for p in model_paths},
        'versions': {name: importlib.metadata.version(name) for name in (
            'mediapipe', 'numpy', 'opencv-contrib-python',
        )},
        'research_versions': {package.metadata['Name']: package.version
                              for package in importlib.metadata.distributions(path=[str(ROOT / 'data/research-python')])},
        'human_review_status': 'PENDING_HUMAN_REVIEW',
        'measurement_approved': False, 'production_promoted': False,
    }
    pipeline.write(staging / 'manifest.json', manifest)
    pipeline.OUT = staging
    summary = pipeline.run_clip(spec)
    folder = staging / 'results/side-arm'
    baseline = pipeline.read(folder / 'candidate.json')['frames']
    variants = [pipeline.read(folder / f'rtmw-{name}.json')['frames']
                for name in ('original', 'padded', 'flipped')]
    image_quality = quality(spec)
    width, height = video['width'], video['height']
    v1, v1_audit = select_candidates(baseline, variants, width, height, image_quality)
    v4, v4_audit = fuse_v4(baseline, v1, variants, image_quality, width, height)
    v5, v5_audit = fuse_v5(baseline, v1, variants, image_quality, v4, width, height)
    pipeline.write(folder / 'pixel-quality.json', image_quality)
    for name, frames, audit in (('v1', v1, v1_audit), ('v4', v4, v4_audit), ('v5', v5, v5_audit)):
        pipeline.write(folder / f'{name}.json', {
            'frames': frames, 'audit': audit, 'source_sha256': source_hash,
            'measurement_approved': False,
        })

    frames = []
    keyframes = {0, len(v5) - 1}
    for index, frame in enumerate(v5):
        segment = frame['offline_elbow_segment_v5']
        if index and segment['review_valid'] != frames[-1]['review_valid']:
            keyframes.update((index - 1, index))
        frames.append({
            'index': index, 't': frame['t'], 'source_t': source_times[index],
            'variants': {name: result[index]['landmarks'] for name, result in (
                ('baseline', baseline), ('v4', v4), ('v5', v5),
            )},
            'review_valid': segment['review_valid'], 'reasons': segment['reasons'],
            'segment_id': segment['segment_id'], 'measurement_approved': False,
            'elbow': None, 'wrist_height': None,
        })
    pipeline.write(staging / 'run.json', {
        'status': 'COMPLETED_PENDING_HUMAN_REVIEW', 'pipeline': summary,
        'review_valid_frames': sum(f['review_valid'] for f in frames),
        'invalid_frames': v5_audit['invalid_frames'], 'references': [],
        'measurement_approved': False, 'production_promoted': False,
    })
    keyframe_labels = {0: '片段开始', len(frames) - 1: '片段结束'}
    pipeline.write(staging / 'preview.json', {
        'id': 'elbow-v5-rebuilt', 'name': '侧面肘点 · 本机重建实验',
        'media_url': '/api/experiments/elbow-v5/media',
        'video': {'name': 'side-arm.mp4', **video, 'frame_count': len(frames),
                  'duration': times[-1] + 1 / video['fps']},
        'frames': frames, 'references': [],
        'measurement_approved': False, 'production_promoted': False,
        'source_sha256': source_hash, 'run_sha256': pipeline.digest(staging / 'run.json'),
        'provenance': {'kind': 'rebuilt', 'created_at': manifest['created_at'],
                       'source_url': SOURCE_URL},
        'keyframes': [{'index': i, 'label': keyframe_labels.get(i, '状态边界')}
                      for i in sorted(keyframes)],
    })
    pipeline.write(staging / 'receipt.json', {
        'assets': {p.relative_to(staging).as_posix(): pipeline.digest(p)
                   for p in sorted(staging.rglob('*')) if p.is_file()},
    })
    return len(frames), len(v5_audit['invalid_frames'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Downloaded BV1ST411g7sR teaching video')
    args = parser.parse_args()
    if DESTINATION.exists():
        raise ValueError(f'A rebuilt experiment already exists at {DESTINATION}')
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='elbow-v5-rebuild-', dir=DESTINATION.parent))
    print(f'Rebuilding in {staging}', flush=True)
    try:
        frame_count, unavailable = build(args.source.resolve(), staging)
        staging.rename(DESTINATION)
    except Exception as error:
        pipeline.write(staging / 'failure.json', {'status': 'FAILED', 'error': repr(error)})
        raise
    print(f'Ready: {DESTINATION}; {frame_count} frames, {unavailable} unavailable, 0 human labels', flush=True)


if __name__ == '__main__':
    main()
