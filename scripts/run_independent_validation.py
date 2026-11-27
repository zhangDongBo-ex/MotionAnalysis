"""Register raw-only selections, then run a frozen offline pipeline without labels."""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FREEZE = ROOT / 'validation/independent-v1-freeze.json'
DATASET = ROOT / 'validation/independent-v1-dataset.json'
OUT = ROOT / 'data/qa/independent-v1'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def now():
    return datetime.now(timezone.utc).isoformat()


def verify_hashes(manifest, root=ROOT):
    for field in ('code_sha256', 'model_sha256'):
        for name, expected in manifest[field].items():
            if digest(root / name) != expected:
                raise ValueError(f'Frozen file changed: {name}')


def register():
    import cv2
    import numpy as np
    if DATASET.exists():
        raise ValueError('Dataset already registered; do not overwrite a holdout registration')
    verify_hashes(read(FREEZE))
    selection_path = ROOT / 'validation/independent-v1-selection.json'
    selection = read(selection_path)
    excluded_path = ROOT / 'validation/prior-source-exclusions.json'
    excluded = {r['id'] for r in read(excluded_path)}
    rows = []
    for spec in selection['clips']:
        if spec['source_id'] in excluded:
            raise ValueError('Previously inspected development source')
        source = ROOT / spec['input']
        cap = cv2.VideoCapture(str(source))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if abs(fps - spec['fps']) > .001:
            raise ValueError('Source cadence changed')
        destination = OUT / 'clips' / f'{spec["id"]}.mp4'
        destination.parent.mkdir(parents=True, exist_ok=True)
        start, end = spec['start_frame'], spec['end_frame_exclusive']
        command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source),
                   '-vf', f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS',
                   '-fps_mode', 'passthrough', '-an', '-c:v', 'libx264', '-crf', '18',
                   '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)]
        subprocess.run(command, check=True)
        cap = cv2.VideoCapture(str(destination))
        video = {'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                 'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                 'fps': cap.get(cv2.CAP_PROP_FPS)}
        times = []
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 5))
        cap.release()
        if len(times) != end - start or not np.allclose(times, np.arange(len(times))/fps, atol=.00001):
            raise ValueError('Cut must retain exact frame count and native cadence')
        grid = sorted(set(round(i * (len(times)-1) / 11) for i in range(12)))
        critical = [i for i, t in enumerate(times)
                    if spec['critical_window'][0]-.00001 <= t <= spec['critical_window'][1]+.00001]
        rows.append({**spec, 'path': destination.relative_to(ROOT).as_posix(),
                     'source_input_sha256': digest(source), 'source_info_sha256': digest(ROOT/spec['info']),
                     'sha256': digest(destination), 'video': video, 'frame_count': len(times),
                     'times': times, 'fixed_review_frames': sorted(set(grid + critical)),
                     'source_range_seconds': [spec['input_source_start']+start/fps,
                                              spec['input_source_start']+end/fps],
                     'transcoding': 'Downloaded source section then H.264 frame trim; no fps conversion, interpolation or spatial resize'})
    dataset = {**selection, 'registered_utc': now(), 'freeze_sha256': digest(FREEZE),
               'selection_sha256': digest(selection_path), 'prior_exclusions_sha256': digest(excluded_path),
               'runner_sha256': digest(Path(__file__)), 'clips': rows}
    write(DATASET, dataset)
    print('Registered', len(rows), 'clips;', sum(r['frame_count'] for r in rows), 'frames', flush=True)


def reverse_infer(source, spec, forward):
    import cv2
    import mediapipe as mp
    video, roi = spec['video'], spec['roi']
    w, h = video['width'], video['height']
    x0, y0, x1, y1 = [int(n*s) for n, s in zip(roi, [w, h]*2)]
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/pose_landmarker_heavy.task')),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=.5, min_pose_presence_confidence=.5, min_tracking_confidence=.5)
    cap = cv2.VideoCapture(str(source))
    back, last_stamp = [], -1
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for target in reversed(forward):
                cap.set(cv2.CAP_PROP_POS_MSEC, target['t']*1000)
                ok, image = cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-target['t']) > .0001:
                    raise ValueError('Exact reverse timestamp required')
                stamp = max(last_stamp+1, round((forward[-1]['t']-target['t'])*1000))
                last_stamp = stamp
                rgb = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), stamp)
                points = None
                if result.pose_landmarks:
                    points = [[round((p.x*(x1-x0)+x0)/w, 5), round((p.y*(y1-y0)+y0)/h, 5),
                               round(p.z, 5), round(min(p.visibility or 0, p.presence or 0), 4)]
                              for p in result.pose_landmarks[0]]
                back.append({'t': target['t'], 'landmarks': points})
    finally:
        cap.release()
    return list(reversed(back))


def run_clip(spec):
    from backend.pose import infer_video
    from backend.metrics import measure
    from backend.refinement import refine_elbows
    from backend.wrist_refinement import refine_wrist_identity
    from backend.wrist_observation import refine_observed_wrists
    started = time.monotonic()
    source, video = ROOT/spec['path'], spec['video']
    if digest(source) != spec['sha256']:
        raise ValueError('Registered video changed')
    folder = OUT/'results'/spec['id']
    folder.mkdir(parents=True, exist_ok=False)
    clip = {'start': 0, 'end': spec['times'][-1], 'anchor': spec['anchor']}

    def save(name, frames):
        metrics = measure(frames, video, clip, spec['hand'])
        record = {'frames': frames, 'metrics': metrics, 'video': video, 'clip': clip,
                  'hand': spec['hand'], 'roi': spec['roi'], 'source_sha256': spec['sha256']}
        write(folder/f'{name}.json', record)
        return record

    print(spec['id'], 'forward and reverse Heavy VIDEO', flush=True)
    frames, _ = infer_video(source, video, clip, spec['roi'], ROOT/'models/pose_landmarker_heavy.task')
    if [f['t'] for f in frames] != spec['times']:
        raise ValueError('Forward frame/timestamp mismatch')
    baseline = save('baseline', frames)
    back = reverse_infer(source, spec, frames)
    save('backward', back)
    elbow = refine_elbows(frames, back, video['width'], video['height'], spec['hand'], policy='burst-v2')
    save('elbow', elbow)
    wrists = refine_wrist_identity(elbow, video['width'], video['height'])
    save('identity', wrists)
    variants = []
    for variant in ('original', 'padded', 'flipped'):
        print(spec['id'], 'RTMW', variant, flush=True)
        output = folder/f'rtmw-{variant}.json'
        with (folder/f'rtmw-{variant}.log').open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, str(ROOT/'scripts/inspect_rtmw_candidates.py'),
                            str(source), str(folder/'elbow.json'), str(output), '--variant', variant],
                           stdout=log, stderr=subprocess.STDOUT, check=True, cwd=ROOT)
        variants.append(read(output)['frames'])
    candidate_frames = refine_observed_wrists(wrists, variants, video['width'], video['height'])
    candidate = save('candidate', candidate_frames)
    changed = [i for i, (a, b) in enumerate(zip(frames, candidate_frames))
               if a['landmarks'] != b['landmarks']]
    shoulders_unchanged = all(a['landmarks'] is None or
                              all(a['landmarks'][j] == b['landmarks'][j] for j in (11, 12))
                              for a, b in zip(frames, candidate_frames))
    result = {'id': spec['id'], 'status': 'COMPLETED_PENDING_HUMAN_REVIEW', 'frame_count': len(frames),
              'missing_pose_frames': sum(f['landmarks'] is None for f in frames),
              'baseline_coverage': baseline['metrics']['coverage'],
              'candidate_coverage': candidate['metrics']['coverage'],
              'baseline_quality': baseline['metrics']['quality_summary'],
              'candidate_quality': candidate['metrics']['quality_summary'],
              'changed_frames': changed, 'shoulders_unchanged': shoulders_unchanged,
              'elapsed_seconds': round(time.monotonic()-started, 2),
              'human_accuracy': None, 'promotion': 'NOT_EVALUATED',
              'audit': {key: {'applied_frames': [i for i, f in enumerate(candidate_frames) if f.get(key, {}).get('applied')],
                              'reasons': dict(Counter(f.get(key, {}).get('reason', 'no_reason') for f in candidate_frames))}
                        for key in ('refinement', 'wrist_refinement', 'wrist_observation')},
              'image_trigger_frames': [i for i, f in enumerate(candidate_frames) if f['wrist_observation']['triggered']],
              'image_evidence_reasons': dict(Counter(f['wrist_observation']['evidence']['reason'] for f in candidate_frames)),
              'artifact_sha256': {p.name: digest(p) for p in sorted(folder.glob('*.json'))}}
    write(folder/'summary.json', result)
    print(spec['id'], 'finished:', len(changed), 'changed frames; accuracy pending human review', flush=True)
    return result


def run():
    dataset = read(DATASET)
    if dataset['freeze_sha256'] != digest(FREEZE) or dataset['runner_sha256'] != digest(Path(__file__)):
        raise ValueError('Freeze or registered runner changed')
    verify_hashes(read(FREEZE))
    receipt = OUT/'run.json'
    if receipt.exists():
        raise ValueError('Run already started; preserve failures, do not silently overwrite')
    report = {'started_utc': now(), 'dataset_sha256': digest(DATASET), 'freeze_sha256': digest(FREEZE),
              'status': 'RUNNING', 'reference_status': 'PENDING_HUMAN_REVIEW', 'clips': []}
    write(receipt, report)
    for spec in dataset['clips']:
        try:
            report['clips'].append(run_clip(spec))
        except Exception as error:
            report['clips'].append({'id': spec['id'], 'status': 'FAILED', 'error': repr(error)})
            print(spec['id'], 'FAILED', repr(error), flush=True)
        write(receipt, report)
    verify_hashes(read(FREEZE))
    report.update(completed_utc=now(), frozen_hashes_verified=True,
                  status='FAILED' if any(r['status']=='FAILED' for r in report['clips']) else 'COMPLETED_PENDING_HUMAN_REVIEW')
    write(receipt, report)
    if report['status'] == 'FAILED':
        raise SystemExit(1)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['register', 'run'])
    args = parser.parse_args()
    register() if args.command == 'register' else run()
