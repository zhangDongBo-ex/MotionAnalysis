"""Prepare raw holdout references before inference; package frozen raw/v5 later."""
import argparse
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import JOINTS, SCHEMA, validate_frames
from scripts.prepare_teaching_validation import source_timestamps, verify_timestamps

QA = ROOT/'data/qa'
OUT = QA/'teaching-v5-holdout'
DATASET = 'teaching-v5-holdout-v1'
DATA = QA/f'arm-validation-{DATASET}'
COMPARISON = QA/f'arm-validation-{DATASET}-comparison'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def check_freeze():
    frozen = read(OUT/'freeze.json')
    for group in ('protected_hashes', 'code_sha256'):
        for path, expected in frozen[group].items():
            assert sha(ROOT/path) == expected, path
    for path, expected in frozen['snapshot_sha256'].items():
        assert sha(OUT/path) == expected, path
    return frozen


def prepare():
    import cv2
    frozen = check_freeze()
    assert not DATA.exists() and not (OUT/'selection.json').exists()
    source = next(c for c in read(QA/'local-teaching-video-quality/assessment.json')['candidates'] if c['id'] == 'V17')
    path = Path(source['source_path'])
    source_hash = sha(path)
    matches, scanned, skipped = [], 0, []
    for record in (ROOT/'data').rglob('*.json'):
        if record.stat().st_size > 30_000_000:
            skipped.append(str(record.relative_to(ROOT)))
            continue
        scanned += 1
        text = record.read_text(encoding='utf-8-sig', errors='replace')
        if path.name in text or json.dumps(path.name, ensure_ascii=True)[1:-1] in text or source_hash in text:
            matches.append(str(record.relative_to(ROOT)))
    assert all('local-teaching-video-quality' in p for p in matches), matches
    assert not skipped, 'Inspect unscanned records before claiming unused source'
    selection = {'selected_at': now(), 'dataset_id': DATASET, 'candidate': 'V17',
                 'source_path': str(path), 'source_sha256': source_hash, 'window': [1129, 1133],
                 'source_usage_audit': {'scanned_json_files': scanned, 'matching_records': matches,
                                        'skipped_files': skipped, 'prior_use': 'raw-video quality screening only'},
                 'reason': 'Different source file, clothes and action from A/B; complete raise/swing/recovery sequence. Selected from prior raw-video quality assessment, without model predictions.',
                 'limitations': 'Same instructor, single clip; long sleeves, occlusion and motion blur may make some joints unjudgeable. Not cross-person generalization.',
                 'sample_method': '15 uniformly spaced native frame indices including endpoints, fixed before AI references and all new inference',
                 'frozen_v5_sha256': sha(OUT/'freeze.json'), 'new_clip_inference_started': False}
    write(OUT/'selection.json', selection)
    DATA.mkdir()
    pts = source_timestamps(path, 1129, 1133)
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-ss', '1129', '-i', str(path),
               '-vf', 'trim=start=0:end=4,setpts=PTS-STARTPTS', '-t', '4', '-an', '-fps_mode', 'passthrough',
               '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(DATA/'video.mp4')]
    subprocess.run(command, check=True, timeout=90)
    cap = cv2.VideoCapture(str(DATA/'video.mp4'))
    width, height, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    indices = [round(i*(len(pts)-1)/14) for i in range(15)]
    times, rows = [], []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        index = len(times)
        t = round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, 6)
        times.append(t)
        if index in indices:
            assert cv2.imwrite(str(DATA/f'frame-{index:03d}.png'), bgr)
            rows.append({'index': index, 't': t, 'source_t': pts[index], 'confirmed': False, 'note': '',
                         'joints': {j: {'status': 'unreviewed', 'xy': None, 'uncertainty_px': None} for j in JOINTS}})
    cap.release()
    verify_timestamps(pts, times)
    assert len(rows) == 15
    seed = {'schema': SCHEMA, 'dataset_id': DATASET, 'kind': 'ai', 'human_attestation': False,
            'created_at': now(), 'prior_model_exposure': False, 'source_sha256': sha(DATA/'video.mp4'), 'hand': 'right',
            'source': {'url': None, 'kind': 'local', 'path': str(path), 'title': path.stem,
                       'download_sha256': source_hash, 'start_s': 1129, 'end_s_exclusive': 1133},
            'video': {'width': width, 'height': height, 'fps': fps, 'frame_count': len(times), 'duration': 4, 'timestamps': times},
            'selection': {'method': selection['sample_method'], 'sample_indices': indices,
                          'description': '冻结 v5 后预先选定的新视频 C：挥拍（2）18:49–18:53。15 帧等间隔抽样，先由 AI 目测原图提供参考，再运行冻结算法；请核对右肩、右肘、右腕，长袖或模糊处可标为不确定。',
                          'evaluation_scope': '未参与 v5 调参的新来源片段；同一示范者的一段 AI 辅助人工验证，不代表跨人群泛化。人工复核完成前隐藏算法结果，两版共用同一份保存参考。'},
            'crop': [650, 180, 1450, 930], 'frames': rows,
            'review_protocol': 'predeclared_holdout'}
    write(DATA/'ai-reference.json', seed)
    write(DATA/'source-timing.json', {'source_path': str(path), 'source_sha256': source_hash, 'requested_window': [1129, 1133],
                                    'source_presentation_times': pts, 'clip_presentation_times': times, 'command': command,
                                    'verified_max_error_s': max(abs(t-(s-pts[0])) for s, t in zip(pts, times))})
    write(DATA/'freeze.json', {'v5_freeze_sha256': sha(OUT/'freeze.json'), 'selection_sha256': sha(OUT/'selection.json'),
                             'sample_indices': indices, 'raw_frame_sha256': {f'frame-{i:03d}.png': sha(DATA/f'frame-{i:03d}.png') for i in indices},
                             'prior_model_exposure': False, 'human_attestation': False})
    print('Prepared raw clip:', width, height, len(times), 'frames;', indices, flush=True)


def seed_reference():
    assert not (DATA/'result.json').exists() and not (DATA/'evaluation-plan.json').exists()
    seed, visual = read(DATA/'ai-reference.json'), read(OUT/'visual-reference.json')
    assert visual['method'] == 'AI visual estimates from native source images, without model predictions'
    assert [r['index'] for r in visual['frames']] == [r['index'] for r in seed['frames']]
    for target, ref in zip(seed['frames'], visual['frames']):
        target.update(joints=ref['joints'], note=ref['note'], confirmed=False)
    seed.update(reference_method=visual['method'], ai_reference_completed_at=now())
    validate_frames(seed['frames'], seed)
    assert all(p['status'] != 'unreviewed' for f in seed['frames'] for p in f['joints'].values())
    write(DATA/'ai-reference.json', seed)
    print('Prepared 15 unconfirmed AI visual references; no model inference yet.', flush=True)


def measure_rows(frames, seed, clip, invalid_source=None):
    from backend.metrics import measure
    metrics = measure(frames, seed['video'], clip, 'right')
    for i, (f, m) in enumerate(zip(frames, metrics['series'])):
        joints = {}
        for key, j in zip(JOINTS, (12, 14, 16)):
            p = f['landmarks'][j] if f['landmarks'] else None
            joints[key] = {'xy': [p[0]*seed['video']['width'], p[1]*seed['video']['height']] if p else None,
                           'confidence': p[3] if p else None,
                           'usable': p is not None and p[3] >= .6 and 0 <= p[0] < 1 and 0 <= p[1] < 1}
        f['joints'] = joints
        f['angle'] = m['elbow'] if all(p['usable'] for p in joints.values()) else None
        if invalid_source is not None and invalid_source[i]['angle'] is None:
            f['angle'] = None
    return metrics


def run():
    from backend.pose import infer_video
    from backend.pose_stabilization_v5 import stabilize_supported_reversals
    from backend.arm_validation import load_state
    frozen = check_freeze()
    assert not (DATA/'evaluation-plan.json').exists() and not COMPARISON.exists()
    seed = read(DATA/'ai-reference.json')
    validate_frames(seed['frames'], seed)
    assert seed['kind'] == 'ai' and not seed['human_attestation'] and not seed['prior_model_exposure']
    assert seed.get('ai_reference_completed_at') and all(not f['confirmed'] for f in seed['frames'])
    assert all(p['status'] != 'unreviewed' for f in seed['frames'] for p in f['joints'].values())
    clip = {'start': 0, 'end': seed['video']['timestamps'][-1], 'anchor': 1.1}
    plan = {'frozen_at': now(), 'dataset_id': DATASET, 'source_sha256': sha(DATA/'video.mp4'),
            'ai_reference_sha256': sha(DATA/'ai-reference.json'), 'v5_freeze_sha256': sha(OUT/'freeze.json'),
            'model_sha256': frozen['model_sha256'], 'code_sha256': frozen['code_sha256'],
            'parameters': {**frozen['parameters'], 'clip': clip}, 'sample_indices': seed['selection']['sample_indices'],
            'predeclared_comparison': 'Unfiltered Heavy IMAGE versus the exact frozen v5, all native frames',
            'evaluation_scope': seed['selection']['evaluation_scope'], 'production_promoted': False}
    write(DATA/'evaluation-plan.json', plan)
    frames, hz = infer_video(DATA/'video.mp4', seed['video'], clip, [0, 0, 1, 1],
                             ROOT/'models/pose_landmarker_heavy.task', mode='IMAGE',
                             progress=lambda p: print(f'Frozen Heavy IMAGE {p:.0%}', flush=True))
    assert len(frames) == seed['video']['frame_count']
    assert all(abs(f['t']-t) < .0001 for f, t in zip(frames, seed['video']['timestamps']))
    metrics = measure_rows(frames, seed, clip)
    baseline = {'schema': 'motion-arm-validation-candidate-v1', 'dataset_id': DATASET,
                'source_sha256': plan['source_sha256'], 'ai_reference_sha256': plan['ai_reference_sha256'],
                'model': 'MediaPipe Heavy IMAGE · 未平滑', 'model_sha256': frozen['model_sha256'],
                'frames': frames, 'sample_hz': hz, 'metrics': metrics,
                'evaluation_plan_sha256': sha(DATA/'evaluation-plan.json'), 'production_promoted': False, 'measurement_approved': False}
    write(DATA/'result.json', baseline)
    COMPARISON.mkdir()
    candidate = stabilize_supported_reversals(frames, seed['video']['width'], seed['video']['height'])
    candidate_metrics = measure_rows(candidate, seed, clip, frames)
    for a, b in zip(frames, candidate):
        if a['angle'] is None:
            assert b['angle'] is None
        if a['landmarks']:
            assert all(p[2:] == q[2:] for p, q in zip(a['landmarks'], b['landmarks']))
    write(COMPARISON/'diagnostic-input.json', {'v5_freeze_sha256': sha(OUT/'freeze.json'),
                                           'baseline_run_sha256': sha(DATA/'result.json'),
                                           'evaluation_plan_sha256': sha(DATA/'evaluation-plan.json'),
                                           'no_parameter_changes': True})
    write(COMPARISON/'result.json', {'schema': 'motion-arm-heavy-comparison-v1', 'dataset_id': DATASET,
        'source_sha256': plan['source_sha256'], 'baseline_run_sha256': sha(DATA/'result.json'),
        'ai_reference_sha256': plan['ai_reference_sha256'], 'model': 'Heavy IMAGE · 冻结稳定候选 v5',
        'model_sha256': frozen['model_sha256'], 'evaluation_scope': plan['evaluation_scope'],
        'completed_at': now(), 'frames': candidate, 'metrics': candidate_metrics, 'sample_hz': hz,
        'measurement_approved': False, 'production_promoted': False})
    assert sha(DATA/'ai-reference.json') == plan['ai_reference_sha256'] and sha(DATA/'video.mp4') == plan['source_sha256']
    check_freeze()
    for folder in (DATA, COMPARISON):
        write(folder/'receipt.json', {'assets': {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
    state = load_state(DATASET)
    assert state['summary']['confirmed'] == 0 and state['kind'] == 'ai'
    assert state['review_protocol'] == 'predeclared_holdout'
    assert not (DATA/'review.json').exists()
    write(OUT/'ready.json', {'dataset_id': DATASET, 'revision': state['revision'], 'kind': 'ai', 'confirmed': 0,
                           'sample_count': 15, 'native_frame_count': len(frames), 'v5_frozen': True,
                           'human_review_required': True, 'model_results_hidden_until_final_review': True,
                           'protected_assets_unchanged': True})
    print('New holdout ready: 0/15 human-confirmed; frozen models stored, no human accuracy conclusion.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'seed', 'run'])
    args = parser.parse_args()
    {'prepare': prepare, 'seed': seed_reference, 'run': run}[args.action]()
