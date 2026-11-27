"""Read-only adapter for one frozen experiment; never creates sessions or jobs."""
import hashlib
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

ROOT = Path(__file__).resolve().parents[1]
QA = 'data/qa/'
V5 = QA + 'elbow-candidate-v5/'
VIDEO = QA + 'clear-teaching-v1/clips/side-arm.mp4'
VIDEO_SHA = '88a8c9f2c77665a4ce4efb9097fed660501dc78fedd18271678af0cd3cc035de'
router = APIRouter(prefix='/api/experiments/elbow-v5')


def read(name, expected=None):
    data = (ROOT / name).read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('实验文件校验失败')
    return json.loads(data)


def load_preview():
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
        return load_preview()
    except FileNotFoundError:
        raise HTTPException(404, '本机未找到 V5 实验数据，请先完成离线实验。')
    except (ValueError, KeyError, AssertionError, StopIteration):
        raise HTTPException(409, '实验数据不完整或校验不一致，已停止加载。')


@router.get('/media')
def media():
    path = ROOT / VIDEO
    if not path.is_file():
        raise HTTPException(404, '实验视频不存在。')
    if hashlib.sha256(path.read_bytes()).hexdigest() != VIDEO_SHA:
        raise HTTPException(409, '视频与实验结果不匹配，已停止加载。')
    return FileResponse(path, media_type='video/mp4')
