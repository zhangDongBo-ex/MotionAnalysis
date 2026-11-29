"""Read-only previews for the frozen experiment and an explicitly rebuilt local run."""
import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from . import experiment_annotations as annotations
from .experiment_summary import build_summary

ROOT = Path(__file__).resolve().parents[1]
QA = 'data/qa/'
V5 = QA + 'elbow-candidate-v5/'
REBUILT = QA + 'elbow-v5-rebuilt/'
VIDEO = QA + 'clear-teaching-v1/clips/side-arm.mp4'
VIDEO_SHA = '88a8c9f2c77665a4ce4efb9097fed660501dc78fedd18271678af0cd3cc035de'
router = APIRouter(prefix='/api/experiments/elbow-v5')


def read(name, expected=None):
    data = (ROOT / name).read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('实验文件校验失败')
    return json.loads(data)


def use_rebuilt():
    return not (ROOT / V5 / 'receipt.json').exists() and (ROOT / REBUILT / 'receipt.json').is_file()


def load_rebuilt_preview():
    receipt = read(REBUILT + 'receipt.json')['assets']
    manifest = read(REBUILT + 'manifest.json', receipt['manifest.json'])
    run = read(REBUILT + 'run.json', receipt['run.json'])
    data = read(REBUILT + 'preview.json', receipt['preview.json'])
    if (manifest['schema'] != 'motion-rebuilt-elbow-v5-v1'
            or run['status'] != 'COMPLETED_PENDING_HUMAN_REVIEW'
            or data['provenance']['kind'] != 'rebuilt'
            or data['run_sha256'] != receipt['run.json']
            or data['source_sha256'] != manifest['video_sha256']
            or data['source_sha256'] != receipt['video.mp4']
            or data['references'] != []
            or data['measurement_approved'] is not False
            or data['production_promoted'] is not False
            or len(data['frames']) != data['video']['frame_count']):
        raise ValueError('重建实验文件不一致')
    return data


def load_preview():
    if use_rebuilt():
        return annotations.add_references(ROOT, load_rebuilt_preview())
    receipt = read(V5 + 'receipt.json')['assets']
    receipt = {k.replace('\\', '/'): v for k, v in receipt.items()}
    manifest = read(V5 + 'manifest.json', receipt['manifest.json'])
    inputs = {k.replace('\\', '/'): v for k, v in manifest['input_sha256'].items()}
    run = read(V5 + 'run.json', receipt['run.json'])
    candidate = read(V5 + 'side-arm/candidate.json', receipt['side-arm/candidate.json'])
    versions = {'baseline': QA + 'clear-teaching-v1/results/side-arm/candidate.json',
                'v4': QA + 'elbow-candidate-v4/side-arm/candidate.json'}
    variants = {key: read(path, inputs[path])['frames'] for key, path in versions.items()}
    variants['v5'] = candidate['frames']
    assert candidate['source_sha256'] == VIDEO_SHA
    n = len(variants['v5'])
    assert n == 94 and all(len(f) == n for f in variants.values())
    frames = []
    for i, frame in enumerate(variants['v5']):
        assert all(abs(f[i]['t'] - frame['t']) < 1e-6 for f in variants.values())
        segment = frame['offline_elbow_segment_v5']
        frames.append({'index': i, 't': frame['t'], 'source_t': 17.1 + frame['t'],
                       'variants': {key: f[i]['landmarks'] for key, f in variants.items()},
                       'review_valid': segment['review_valid'], 'reasons': segment['reasons'],
                       'segment_id': segment['segment_id'], 'measurement_approved': False,
                       'elbow': None, 'wrist_height': None})
    # Coordinates come from the unchanged, attested files, not from inferred labels.
    references = []
    for group, result in run['references'].items():
        name = next(p for p, sha in inputs.items() if sha == result['human_review_sha256'] and p.endswith('/human-review.json'))
        labels = read(name, result['human_review_sha256'])
        distances = {row['index']: row['distance_px'] for row in result['frames']}
        for ref in labels['frames']:
            if ref['status'] == 'visible':
                references.append({'index': ref['index'], 'xy': ref['xy'], 'group': group,
                                   'distance_px': distances[ref['index']]})
    return {'id': 'elbow-v5', 'name': '侧面肘点 · V5 实验复盘',
            'media_url': '/api/experiments/elbow-v5/media',
            'video': {'name': 'side-arm.mp4', **candidate['video'], 'duration': n / 30, 'frame_count': n},
            'frames': frames, 'references': references,
            'measurement_approved': False, 'production_promoted': False,
            'source_sha256': VIDEO_SHA, 'run_sha256': receipt['run.json']}


@router.get('')
def preview():
    try:
        data = load_preview()
        return {**data, 'summary': build_summary(data)}
    except FileNotFoundError:
        raise HTTPException(404, '本机未找到 V5 实验数据，请先完成离线实验。')
    except (ValueError, KeyError, IndexError, AssertionError, StopIteration):
        raise HTTPException(409, '实验数据不完整或校验不一致，已停止加载。')


@router.get('/media')
def media():
    path, expected = ROOT / VIDEO, VIDEO_SHA
    if use_rebuilt():
        try:
            data = load_rebuilt_preview()
            path, expected = ROOT / REBUILT / 'video.mp4', data['source_sha256']
        except FileNotFoundError:
            raise HTTPException(404, '本机重建实验文件缺失。')
        except (ValueError, KeyError):
            raise HTTPException(409, '本机重建实验校验失败。')
    if not path.is_file():
        raise HTTPException(404, '实验视频不存在。')
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise HTTPException(409, '视频与实验结果不匹配，已停止加载。')
    return FileResponse(path, media_type='video/mp4')


@router.get('/summary')
def export_summary(revision: str | None = None):
    summary = preview()['summary']
    current = summary['reference_revision'] or summary['run_sha256']
    if revision is not None and revision != current:
        raise HTTPException(409, '标注已更新，请刷新实验页后再导出汇总。')
    return JSONResponse(summary, headers={
        'Content-Disposition': f'attachment; filename="elbow-v5-summary-{current[:8]}.json"',
        'Cache-Control': 'no-store',
    })


def review_data():
    if not use_rebuilt():
        raise HTTPException(404, '当前复核工具用于本机重建实验。')
    try:
        return load_rebuilt_preview()
    except (ValueError, KeyError):
        raise HTTPException(409, '实验数据校验失败。')


@router.get('/annotations')
def annotation_state():
    try:
        return annotations.load_state(ROOT, review_data())
    except FileNotFoundError:
        raise HTTPException(404, '尚未准备原图复核包。')
    except (ValueError, KeyError, IndexError):
        raise HTTPException(409, '复核包与当前实验不一致。')


@router.put('/annotations')
def save_annotations(edit: annotations.AnnotationEdit):
    try:
        return annotations.save_review(ROOT, review_data(), edit)
    except FileNotFoundError:
        raise HTTPException(404, '原图复核包缺失。')
    except (ValueError, KeyError, IndexError) as error:
        raise HTTPException(422, str(error))


@router.get('/annotations/frames/{index}')
def annotation_image(index: int):
    state = annotation_state()
    frame = next((f for f in state['frames'] if f['index'] == index), None)
    if frame is None:
        raise HTTPException(404, '该帧未包含在复核包中。')
    path = ROOT / annotations.DIRECTORY / f'frame-{index:03}.png'
    if not path.is_file():
        raise HTTPException(404, '复核原图缺失。')
    if hashlib.sha256(path.read_bytes()).hexdigest() != frame['image_sha256']:
        raise HTTPException(409, '复核原图校验失败。')
    return FileResponse(path, media_type='image/png')
