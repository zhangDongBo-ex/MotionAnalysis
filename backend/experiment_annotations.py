"""Source-bound AI references and user-reviewed annotations for rebuilt experiments."""
import hashlib
import json
import math
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field

DIRECTORY = Path('data/qa/elbow-v5-annotations')
SCHEMA = 'motion-rebuilt-elbow-annotations-v1'
write_lock = threading.Lock()


class AnnotationPoint(BaseModel):
    index: int = Field(ge=0, strict=True)
    status: Literal['unreviewed', 'visible', 'occluded', 'uncertain']
    xy: list[float] | None = Field(default=None, min_length=2, max_length=2)
    uncertainty_px: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    note: str = Field(default='', max_length=500)
    confirmed: bool = False


class AnnotationEdit(BaseModel):
    source_sha256: str
    run_sha256: str
    revision: str
    frames: list[AnnotationPoint] = Field(min_length=1, max_length=94)
    reviewer: str = Field(default='', max_length=100)
    complete: bool = False
    human_attestation: bool = False


def validate_frames(frames, packet):
    if [f['index'] for f in frames] != [f['index'] for f in packet['frames']]:
        raise ValueError('标注帧集合与当前复核包不一致。')
    for frame in frames:
        point = AnnotationPoint.model_validate(frame)
        if point.status == 'visible':
            if point.xy is None or not all(math.isfinite(v) for v in point.xy):
                raise ValueError('可见关节需要有效坐标。')
            x, y = point.xy
            if not (0 <= x < packet['width'] and 0 <= y < packet['height']):
                raise ValueError('标注坐标超出原图。')
            if point.uncertainty_px is None:
                raise ValueError('请填写定位点的主观不确定半径。')
        elif point.xy is not None or point.uncertainty_px is not None:
            raise ValueError('遮挡或不确定状态需清空坐标和半径。')
        if point.status == 'unreviewed' and point.confirmed:
            raise ValueError('待复核帧不能标记为已确认。')


def load_state(root, data):
    directory = root / DIRECTORY
    seed_bytes = (directory / 'ai-reference.json').read_bytes()
    packet = json.loads(seed_bytes)
    if (packet['schema'] != SCHEMA or packet['source_sha256'] != data['source_sha256']
            or packet['run_sha256'] != data['run_sha256']
            or packet['width'] != data['video']['width'] or packet['height'] != data['video']['height']
            or packet['kind'] != 'ai' or packet['human_attestation'] is not False):
        raise ValueError('标注包与当前视频或实验不匹配。')
    if (not packet['frames'] or len({f['index'] for f in packet['frames']}) != len(packet['frames'])
            or any(f.get('confirmed', False) for f in packet['frames'])):
        raise ValueError('AI 初始标注必须为未确认的独立帧。')
    validate_frames(packet['frames'], packet)
    for frame in packet['frames']:
        source = data['frames'][frame['index']]
        if frame['t'] != source['t'] or frame['source_t'] != source['source_t']:
            raise ValueError('标注帧时间与实验不一致。')
    saved_path = directory / 'review.json'
    saved_bytes = saved_path.read_bytes() if saved_path.exists() else b''
    saved = json.loads(saved_bytes) if saved_bytes else {
        'kind': 'ai', 'reviewer': '', 'human_attestation': False, 'frames': packet['frames'],
    }
    if saved_bytes:
        if any(saved[key] != packet[key] for key in ('schema', 'source_sha256', 'run_sha256')):
            raise ValueError('已保存复核与当前实验不匹配。')
        validate_frames(saved['frames'], packet)
        if saved['kind'] not in ('draft', 'human'):
            raise ValueError('未知复核状态。')
        if saved['human_attestation'] is not (saved['kind'] == 'human'):
            raise ValueError('复核状态与本人声明不一致。')
        if saved['kind'] == 'human' and (not saved['human_attestation'] or not saved['reviewer'].strip()
                                       or not all(f['confirmed'] for f in saved['frames'])):
            raise ValueError('人工复核确认记录不完整。')
    rows = []
    for source, edited in zip(packet['frames'], saved['frames']):
        rows.append({**source, **AnnotationPoint.model_validate(edited).model_dump(),
                     'image_url': f"/api/experiments/elbow-v5/annotations/frames/{source['index']}"})
    return {
        'schema': SCHEMA, 'source_sha256': packet['source_sha256'], 'run_sha256': packet['run_sha256'],
        'width': packet['width'], 'height': packet['height'], 'joint_name': packet['joint_name'],
        'kind': saved['kind'], 'reviewer': saved['reviewer'],
        'reviewed_at': saved.get('reviewed_at'),
        'human_attestation': saved['human_attestation'], 'frames': rows,
        'revision': hashlib.sha256(seed_bytes + saved_bytes).hexdigest(),
    }


def add_references(root, data):
    if not (root / DIRECTORY / 'ai-reference.json').is_file():
        return data
    state = load_state(root, data)
    references = []
    for point in state['frames']:
        if point['status'] != 'visible':
            continue
        frame = data['frames'][point['index']]
        distances = {}
        for variant, landmarks in frame['variants'].items():
            distances[variant] = None
            if landmarks:
                xy = [landmarks[14][0] * state['width'], landmarks[14][1] * state['height']]
                distances[variant] = math.dist(xy, point['xy'])
        references.append({
            'index': point['index'], 'xy': point['xy'], 'group': 'rebuilt-review',
            'distance_px': distances, 'kind': state['kind'],
            'uncertainty_px': point['uncertainty_px'], 'note': point['note'],
        })
    return {**data, 'references': references, 'reference_provenance': {
        'revision': state['revision'], 'reviewed_at': state['reviewed_at'], 'assisted_by_ai': True,
    }, 'annotations': {
        'kind': state['kind'], 'total': len(state['frames']), 'visible': len(references),
        'confirmed': sum(f['confirmed'] for f in state['frames']), 'reviewer': state['reviewer'],
    }}


def save_review(root, data, edit):
    with write_lock:
        state = load_state(root, data)
        if edit.source_sha256 != state['source_sha256'] or edit.run_sha256 != state['run_sha256']:
            raise HTTPException(409, '实验数据已变化，请重新打开复核面板。')
        if edit.revision != state['revision']:
            raise HTTPException(409, '另一页面已保存修改，请重新打开面板后继续。')
        frames = [point.model_dump() for point in edit.frames]
        validate_frames(frames, state)
        if edit.complete and (not edit.human_attestation or not edit.reviewer.strip()
                              or not all(f['confirmed'] for f in frames)):
            raise ValueError('请逐帧确认、填写复核者姓名，并勾选本人复核声明。')
        saved = {
            'schema': SCHEMA, 'source_sha256': state['source_sha256'], 'run_sha256': state['run_sha256'],
            'kind': 'human' if edit.complete else 'draft', 'reviewer': edit.reviewer.strip(),
            'human_attestation': edit.complete, 'reviewed_at': datetime.now(timezone.utc).isoformat(),
            'qualification_verified': False, 'assisted_by_ai': True, 'frames': frames,
        }
        directory = root / DIRECTORY
        temporary = directory / f'.review-{uuid4().hex}.tmp'
        try:
            temporary.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf-8')
            temporary.replace(directory / 'review.json')
        finally:
            temporary.unlink(missing_ok=True)
        return load_state(root, data)
