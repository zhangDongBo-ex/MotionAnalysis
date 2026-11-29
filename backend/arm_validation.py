"""A separate, source-bound three-joint validation set; never promotes production."""
import hashlib
import json
import math
import statistics
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = Path('data/qa/arm-validation-v1')
COMPARISON_DIRECTORY = Path('data/qa/arm-validation-heavy-v1')
DEFAULT_DATASET = 'original'
DIAGNOSTIC_DIRECTORIES = {
    'teaching-arm-v1': Path('data/qa/teaching-b102-diagnosis'),
}
TEACHING_DATASETS = {
    'teaching-elbow-v1': {'directory': Path('data/qa/arm-validation-teaching-elbow-v1'),
                          'comparison': Path('data/qa/arm-validation-teaching-elbow-heavy-v1'),
                          'title': '本地教学 A · 引拍肘 · 12:45–12:49'},
    'teaching-arm-v1': {'directory': Path('data/qa/arm-validation-teaching-arm-v1'),
                        'comparison': Path('data/qa/arm-validation-teaching-arm-heavy-v1'),
                        'title': '本地教学 B · 引拍手臂 · 01:15–01:19'},
}
SUPPLEMENTAL_DATASETS = {
    'teaching-elbow-v4-extra': {
        'directory': Path('data/qa/arm-validation-teaching-elbow-v4-extra'),
        'comparison': Path('data/qa/arm-validation-teaching-elbow-v4-extra-comparison'),
        'title': 'v4 补充复核 A · 2 帧（#4、#19）',
        'comparison_labels': {'baseline': '稳定候选 v3', 'comparison': '稳定候选 v4'},
    },
    'teaching-arm-v4-extra': {
        'directory': Path('data/qa/arm-validation-teaching-arm-v4-extra'),
        'comparison': Path('data/qa/arm-validation-teaching-arm-v4-extra-comparison'),
        'title': 'v4 补充复核 B · 4 帧（#18、#77、#78、#118）',
        'comparison_labels': {'baseline': '稳定候选 v3', 'comparison': '稳定候选 v4'},
    },
}
HOLDOUT_DATASETS = {
    'teaching-v5-holdout-v1': {
        'directory': Path('data/qa/arm-validation-teaching-v5-holdout-v1'),
        'comparison': Path('data/qa/arm-validation-teaching-v5-holdout-v1-comparison'),
        'title': 'v5 新视频验证 C · 挥拍 · 18:49–18:53',
        'comparison_labels': {'baseline': 'Heavy IMAGE 未平滑', 'comparison': '冻结稳定候选 v5'},
        'review_protocol': 'predeclared_holdout',
    },
}
DIAGNOSTIC_DATASETS = {
    'teaching-c85-review-v1': {
        'directory': Path('data/qa/arm-validation-teaching-c85-review-v1'),
        'comparison': Path('data/qa/arm-validation-teaching-c85-review-v1-comparison'),
        'title': 'C 段 #85 · 诊断后单帧复核（原记录保留）',
        'comparison_labels': {'baseline': 'Heavy IMAGE 未平滑', 'comparison': '冻结稳定候选 v5'},
        'review_protocol': 'posthoc_reference_audit',
    },
    'teaching-c119-review-v1': {
        'directory': Path('data/qa/arm-validation-teaching-c119-review-v1'),
        'comparison': Path('data/qa/arm-validation-teaching-c119-review-v1-comparison'),
        'title': 'C 段 #119 · 诊断后单帧复核（原记录保留）',
        'comparison_labels': {'baseline': 'Heavy IMAGE 未平滑', 'comparison': '冻结稳定候选 v5'},
        'review_protocol': 'posthoc_reference_audit',
    },
}
DATASETS = {**TEACHING_DATASETS, **SUPPLEMENTAL_DATASETS, **HOLDOUT_DATASETS, **DIAGNOSTIC_DATASETS}
JOINTS = ('shoulder', 'elbow', 'wrist')
SCHEMA = 'motion-arm-validation-v1'
router = APIRouter(prefix='/api/experiments/arm-validation')
write_lock = threading.Lock()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class JointEdit(BaseModel):
    status: Literal['visible', 'occluded', 'uncertain', 'unreviewed']
    xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    uncertainty_px: float | None = Field(default=None, gt=0, le=100, allow_inf_nan=False)


class FrameEdit(BaseModel):
    index: int = Field(ge=0, strict=True)
    joints: dict[str, JointEdit]
    confirmed: bool = False
    note: str = Field(default='', max_length=500)


class ReviewEdit(BaseModel):
    dataset_id: str = DEFAULT_DATASET
    source_sha256: str
    run_sha256: str
    revision: str
    frames: list[FrameEdit] = Field(min_length=1, max_length=100)
    reviewer: str = Field(default='', max_length=100)
    complete: bool = False
    human_attestation: bool = False


def angle(points):
    """Angle at elbow, in original image pixels (never normalized aspect ratio)."""
    if any(p is None for p in points):
        return None
    a, b, c = points
    u, v = [a[i] - b[i] for i in (0, 1)], [c[i] - b[i] for i in (0, 1)]
    length = math.hypot(*u) * math.hypot(*v)
    if length < 1e-6:
        return None
    return math.degrees(math.acos(max(-1, min(1, sum(x * y for x, y in zip(u, v)) / length))))


def validate_frames(frames, seed):
    if [f['index'] for f in frames] != [f['index'] for f in seed['frames']]:
        raise ValueError('复核帧集合不一致。')
    for row in frames:
        f = FrameEdit.model_validate(row)
        if set(f.joints) != set(JOINTS):
            raise ValueError('每帧需要肩、肘、腕三个关节。')
        for p in f.joints.values():
            if p.status == 'visible':
                if (p.xy is None or not all(math.isfinite(v) for v in p.xy)
                        or not 0 <= p.xy[0] < seed['video']['width']
                        or not 0 <= p.xy[1] < seed['video']['height'] or p.uncertainty_px is None):
                    raise ValueError('可见关节需要图内坐标和不确定半径。')
            elif p.xy is not None or p.uncertainty_px is not None:
                raise ValueError('不可见或待处理的关节需要清空坐标和半径。')
            if f.confirmed and p.status == 'unreviewed':
                raise ValueError('请先处理本帧全部三个关节。')


def dataset_directory(dataset=DEFAULT_DATASET):
    if dataset == DEFAULT_DATASET:
        return ROOT / DIRECTORY
    if dataset not in DATASETS:
        raise HTTPException(404, '验证样本不存在。')
    return ROOT / DATASETS[dataset]['directory']


def dataset_title(dataset):
    return '原公开视频 · 洁宝高远球（含 #52 复查）' if dataset == DEFAULT_DATASET else DATASETS[dataset]['title']


def load_assets(dataset=DEFAULT_DATASET):
    directory = dataset_directory(dataset)
    receipt_bytes = (directory / 'receipt.json').read_bytes()
    receipt = json.loads(receipt_bytes)
    if not {'ai-reference.json', 'video.mp4', 'result.json', 'freeze.json'} <= set(receipt['assets']):
        raise ValueError('验证包缺少必要的校验项。')
    for name, expected in receipt['assets'].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != expected:
            raise ValueError('验证素材校验失败。')
    seed_bytes = (directory / 'ai-reference.json').read_bytes()
    seed = json.loads(seed_bytes)
    run = json.loads((directory / 'result.json').read_bytes())
    if (seed['schema'] != SCHEMA or seed['kind'] != 'ai' or seed['human_attestation'] is not False
            or (dataset != DEFAULT_DATASET and seed.get('dataset_id') != dataset)
            or any(f['confirmed'] for f in seed['frames'])
            or len(set(f['index'] for f in seed['frames'])) != len(seed['frames'])
            or not seed['frames'] or seed['source_sha256'] != digest(directory / 'video.mp4')
            or run['ai_reference_sha256'] != hashlib.sha256(seed_bytes).hexdigest()
            or run['source_sha256'] != seed['source_sha256']):
        raise ValueError('视频、AI 参考与算法结果不匹配。')
    validate_frames(seed['frames'], seed)
    if not {f"frame-{f['index']:03d}.png" for f in seed['frames']} <= set(receipt['assets']):
        raise ValueError('原图缺少校验项。')
    if len(run['frames']) != seed['video']['frame_count']:
        raise ValueError('算法帧数与视频不一致。')
    for row in seed['frames']:
        if abs(run['frames'][row['index']]['t'] - row['t']) > .001:
            raise ValueError('抽样帧时间不一致。')
    return directory, seed_bytes, seed, run, digest(directory / 'result.json')


def stats(values):
    return {'count': len(values), 'mean': statistics.mean(values) if values else None,
            'median': statistics.median(values) if values else None,
            'max': max(values) if values else None}


def build_summary(seed, run, rows, kind):
    position_errors = {key: [] for key in JOINTS}
    available = {key: 0 for key in JOINTS}
    within = {key: 0 for key in JOINTS}
    angle_errors, signed_errors, comparisons = [], [], []
    for row in rows:
        prediction = run['frames'][row['index']]
        reference = [row['joints'][key]['xy'] if row['joints'][key]['status'] == 'visible' else None for key in JOINTS]
        reference_angle = angle(reference)
        errors = {}
        for key, xy in zip(JOINTS, reference):
            p = prediction['joints'][key]
            available[key] += int(xy is not None)
            errors[key] = math.dist(p['xy'], xy) if xy is not None and p['usable'] else None
            if errors[key] is not None:
                position_errors[key].append(errors[key])
                within[key] += int(errors[key] <= row['joints'][key]['uncertainty_px'])
        model_angle = prediction['angle']
        signed = model_angle - reference_angle if model_angle is not None and reference_angle is not None else None
        if signed is not None:
            signed_errors.append(signed)
            angle_errors.append(abs(signed))
        comparisons.append({'index': row['index'], 'reference_angle': reference_angle,
                            'model_angle': model_angle, 'angle_error': abs(signed) if signed is not None else None,
                            'distance_px': errors})
    valid = sum(f['angle'] is not None for f in run['frames'])
    return {'reference_kind': kind, 'provisional': kind != 'human', 'measurement_approved': False,
            'frame_count': len(run['frames']), 'model_angle_frames': valid,
            'sample_count': len(rows), 'confirmed': sum(f['confirmed'] for f in rows),
            'joints': {key: {**stats(values), 'reference_visible': available[key],
                             'within_subjective_radius': within[key]} for key, values in position_errors.items()},
            'angle': {**stats(angle_errors), 'signed_mean': statistics.mean(signed_errors) if signed_errors else None},
            'comparisons': comparisons}


def load_comparison(seed, baseline, baseline_hash, rows, kind, dataset=DEFAULT_DATASET):
    directory = ROOT / (COMPARISON_DIRECTORY if dataset == DEFAULT_DATASET else DATASETS[dataset]['comparison'])
    if not directory.exists():
        return None
    receipt = json.loads((directory / 'receipt.json').read_bytes())
    if not {'result.json', 'diagnostic-input.json'} <= set(receipt['assets']):
        raise ValueError('增强对照缺少校验项。')
    for name, expected in receipt['assets'].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or digest(path) != expected:
            raise ValueError('增强对照校验失败。')
    run = json.loads((directory / 'result.json').read_bytes())
    if (run['schema'] != 'motion-arm-heavy-comparison-v1'
            or run['source_sha256'] != seed['source_sha256']
            or run['baseline_run_sha256'] != baseline_hash
            or len(run['frames']) != len(baseline['frames'])
            or any(a['t'] != b['t'] for a, b in zip(run['frames'], baseline['frames']))
            or run['measurement_approved'] is not False or run['production_promoted'] is not False):
        raise ValueError('增强对照与当前实验不匹配。')
    summary = build_summary(seed, run, rows, kind)
    original = build_summary(seed, baseline, rows, kind)
    paired = []
    for before, after in zip(original['comparisons'], summary['comparisons']):
        if before['angle_error'] is not None and after['angle_error'] is not None:
            paired.append({'index': before['index'], 'before': before['angle_error'],
                           'after': after['angle_error'], 'gain': before['angle_error'] - after['angle_error']})
    return {'model': run['model'], 'model_sha256': run['model_sha256'],
            'run_sha256': digest(directory / 'result.json'), 'source_sha256': run['source_sha256'],
            'evaluation_scope': run['evaluation_scope'], 'summary': summary,
            'paired_angle_comparison': {'count': len(paired),
                'mean_gain': statistics.mean(row['gain'] for row in paired) if paired else None,
                'improved': [row for row in paired if row['gain'] > .01],
                'worsened': [row for row in paired if row['gain'] < -.01],
                'unchanged': [row for row in paired if abs(row['gain']) <= .01]},
            'predictions': [{'index': row['index'], 'prediction': run['frames'][row['index']]} for row in rows]}


def diagnostic_report_path(state):
    """Expose only a report bound to the current saved reviews and frozen runs."""
    relative = DIAGNOSTIC_DIRECTORIES.get(state['dataset_id'])
    if relative is None:
        return None
    directory = ROOT / relative
    try:
        manifest = json.loads((directory / 'report-manifest.json').read_bytes())
        expected = {key: state[key] for key in ('dataset_id', 'revision', 'source_sha256', 'run_sha256')}
        expected['comparison_sha256'] = state['enhanced']['run_sha256'] if state['enhanced'] else None
        if any(manifest[key] != value for key, value in expected.items()):
            return None
        if manifest['a_review_sha256'] != digest(dataset_directory('teaching-elbow-v1') / 'review.json'):
            return None
        # New reports may also depend on supplemental human references. Hide a
        # stale report as soon as any of those saved reviews changes.
        references = manifest.get('referenced_review_sha256', {})
        if not isinstance(references, dict):
            return None
        for dataset, expected_hash in references.items():
            if dataset not in DATASETS:
                return None
            if digest(dataset_directory(dataset) / 'review.json') != expected_hash:
                return None
        report = directory / 'report.html'
        return report if digest(report) == manifest['report_sha256'] else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_state(dataset=DEFAULT_DATASET):
    directory, seed_bytes, seed, run, run_hash = load_assets(dataset)
    saved_bytes = (directory / 'review.json').read_bytes() if (directory / 'review.json').exists() else b''
    saved = json.loads(saved_bytes) if saved_bytes else {
        'kind': 'ai', 'reviewer': '', 'human_attestation': False, 'frames': seed['frames'],
    }
    if saved_bytes:
        if (saved['schema'] != SCHEMA or saved['source_sha256'] != seed['source_sha256']
                or saved.get('dataset_id', DEFAULT_DATASET) != dataset
                or saved['run_sha256'] != run_hash or saved['kind'] not in ('draft', 'human')):
            raise ValueError('保存的复核与当前验证不匹配。')
        validate_frames(saved['frames'], seed)
        if (saved['human_attestation'] is not (saved['kind'] == 'human')
                or (saved['kind'] == 'human' and (not saved['reviewer'].strip()
                    or not all(f['confirmed'] for f in saved['frames'])))):
            raise ValueError('人工复核声明不完整。')
    query = '' if dataset == DEFAULT_DATASET else f'?dataset={dataset}'
    rows = [{**original, **FrameEdit.model_validate(edited).model_dump(),
             'image_url': f"/api/experiments/arm-validation/frames/{original['index']}{query}",
             'prediction': run['frames'][original['index']]}
            for original, edited in zip(seed['frames'], saved['frames'])]
    state = {**{k: seed[k] for k in ('schema', 'source_sha256', 'video', 'source', 'selection', 'crop', 'hand')},
            'dataset_id': dataset, 'dataset_title': dataset_title(dataset),
            'run_sha256': run_hash, 'model': run['model'], 'model_sha256': run['model_sha256'],
            'kind': saved['kind'], 'reviewer': saved['reviewer'], 'reviewed_at': saved.get('reviewed_at'),
            'human_attestation': saved['human_attestation'], 'frames': rows,
            'revision': hashlib.sha256((b'' if dataset == DEFAULT_DATASET else dataset.encode()) + seed_bytes + run_hash.encode() + saved_bytes).hexdigest(),
            'summary': build_summary(seed, run, rows, saved['kind']),
            'enhanced': load_comparison(seed, run, run_hash, rows, saved['kind'], dataset),
            'media_url': '/api/experiments/arm-validation/media' + query}
    config = DATASETS.get(dataset, {})
    if 'comparison_labels' in config:
        state['comparison_labels'] = config['comparison_labels']
    if 'review_protocol' in config:
        state['review_protocol'] = config['review_protocol']
    if diagnostic_report_path(state) is not None:
        state['diagnostic_report_url'] = f"/api/experiments/arm-validation/diagnostic-report?dataset={dataset}&revision={state['revision']}"
    return state


def checked_state(dataset=DEFAULT_DATASET):
    try:
        return load_state(dataset)
    except FileNotFoundError as error:
        raise HTTPException(404, '新视频验证包尚未准备完成。') from error
    except (ValueError, KeyError, IndexError, TypeError) as error:
        raise HTTPException(409, '新视频验证数据不完整或校验失败。') from error


@router.get('')
def get_state(dataset: str = DEFAULT_DATASET):
    return checked_state(dataset)


@router.get('/datasets')
def get_datasets():
    rows = []
    for dataset in [*DATASETS, DEFAULT_DATASET]:
        row = {'id': dataset, 'title': dataset_title(dataset), 'available': False}
        try:
            state = checked_state(dataset)
            row.update(available=True, kind=state['kind'], confirmed=state['summary']['confirmed'],
                       sample_count=state['summary']['sample_count'], reviewer=state['reviewer'])
        except HTTPException as error:
            row['error'] = error.detail
        rows.append(row)
    available = [row for row in rows if row['available']]
    pending = [row for row in available if row['kind'] != 'human']
    default = (pending or available or [{'id': DEFAULT_DATASET}])[0]['id']
    return {'datasets': rows, 'default_id': default}


@router.put('/annotations')
def put_review(edit: ReviewEdit, dataset: str = DEFAULT_DATASET):
    with write_lock:
        state = checked_state(dataset)
        if edit.dataset_id != dataset or any(getattr(edit, key) != state[key] for key in ('source_sha256', 'run_sha256', 'revision')):
            raise HTTPException(409, '数据或另一页面的保存已变化，请重新打开验证页。')
        frames = [frame.model_dump() for frame in edit.frames]
        try:
            validate_frames(frames, state)
            if edit.complete and (not edit.human_attestation or not edit.reviewer.strip()
                                  or not all(f['confirmed'] for f in frames)):
                raise ValueError('请确认所有帧的三个点、填写姓名并勾选本人复核声明。')
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        saved = {'schema': SCHEMA, 'dataset_id': dataset, 'source_sha256': state['source_sha256'], 'run_sha256': state['run_sha256'],
                 'kind': 'human' if edit.complete else 'draft', 'reviewer': edit.reviewer.strip(),
                 'human_attestation': edit.complete, 'assisted_by_ai': True, 'qualification_verified': False,
                 'reviewed_at': datetime.now(timezone.utc).isoformat(), 'frames': frames}
        directory = dataset_directory(dataset)
        temporary = directory / f'.review-{uuid4().hex}.tmp'
        try:
            temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            temporary.replace(directory / 'review.json')
        finally:
            temporary.unlink(missing_ok=True)
        return checked_state(dataset)


@router.get('/media')
def get_media(dataset: str = DEFAULT_DATASET):
    checked_state(dataset)
    return FileResponse(dataset_directory(dataset) / 'video.mp4', media_type='video/mp4')


@router.get('/frames/{index}')
def get_frame(index: int, dataset: str = DEFAULT_DATASET):
    state = checked_state(dataset)
    if index not in {f['index'] for f in state['frames']}:
        raise HTTPException(404, '该帧不在复核包中。')
    return FileResponse(dataset_directory(dataset) / f'frame-{index:03d}.png', media_type='image/png')


@router.get('/summary')
def get_summary(revision: str, comparison: str | None = None, dataset: str = DEFAULT_DATASET):
    state = checked_state(dataset)
    if revision != state['revision']:
        raise HTTPException(409, '复核已更新，请重新加载后导出。')
    if comparison is not None and (not state['enhanced'] or comparison != state['enhanced']['run_sha256']):
        raise HTTPException(409, '增强对照已变化，请重新加载后导出。')
    return JSONResponse(state, headers={'Cache-Control': 'no-store',
        'Content-Disposition': f'attachment; filename="arm-validation-{dataset}-{revision[:8]}.json"'})


@router.get('/diagnostic-report')
def get_diagnostic_report(revision: str, dataset: str = DEFAULT_DATASET):
    state = checked_state(dataset)
    if revision != state['revision']:
        raise HTTPException(409, '复核已更新，请重新打开诊断报告。')
    report = diagnostic_report_path(state)
    if report is None:
        raise HTTPException(404, '当前复核版本没有匹配的诊断报告。')
    return FileResponse(report, media_type='text/html', headers={
        'Cache-Control': 'no-store',
        'Content-Security-Policy': "default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'",
    })
