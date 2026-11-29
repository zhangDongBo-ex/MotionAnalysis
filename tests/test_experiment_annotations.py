import copy
import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend import experiment_annotations as annotations, experiment_preview as preview


@pytest.fixture
def packet(tmp_path, monkeypatch):
    """Small isolated experiment; no test ever confirms the user's real labels."""
    monkeypatch.setattr(preview, 'ROOT', tmp_path)
    rebuilt = tmp_path / preview.REBUILT
    rebuilt.mkdir(parents=True)
    video = b'test video'
    video_hash = hashlib.sha256(video).hexdigest()
    (rebuilt / 'video.mp4').write_bytes(video)
    (rebuilt / 'manifest.json').write_text(json.dumps({
        'schema': 'motion-rebuilt-elbow-v5-v1', 'video_sha256': video_hash}))
    (rebuilt / 'run.json').write_text(json.dumps({'status': 'COMPLETED_PENDING_HUMAN_REVIEW'}))
    data = {
        'source_sha256': video_hash,
        'run_sha256': hashlib.sha256((rebuilt / 'run.json').read_bytes()).hexdigest(),
        'provenance': {'kind': 'rebuilt'},
        'video': {'width': 480, 'height': 852, 'frame_count': 2},
        'measurement_approved': False, 'production_promoted': False, 'references': [],
        'frames': [{'index': i, 't': i / 30, 'source_t': 17.1 + i / 30,
                    'variants': {'baseline': [[.5, .5]] * 33, 'v4': [[.6, .5]] * 33, 'v5': None}}
                   for i in range(2)],
    }
    (rebuilt / 'preview.json').write_text(json.dumps(data))
    (rebuilt / 'receipt.json').write_text(json.dumps({'assets': {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in rebuilt.iterdir()}}))
    directory = tmp_path / annotations.DIRECTORY
    directory.mkdir(parents=True)
    frames = []
    for frame in data['frames']:
        raw = f"test image {frame['index']}".encode()
        (directory / f"frame-{frame['index']:03}.png").write_bytes(raw)
        frames.append({k: frame[k] for k in ('index', 't', 'source_t')} | {
            'image_sha256': hashlib.sha256(raw).hexdigest(), 'status': 'visible',
            'xy': [240, 426], 'uncertainty_px': 8, 'note': 'AI reference', 'confirmed': False})
    seed = {k: data[k] for k in ('source_sha256', 'run_sha256')} | {
        'schema': annotations.SCHEMA, 'kind': 'ai', 'human_attestation': False,
        'width': 480, 'height': 852, 'joint_name': 'right elbow', 'frames': frames}
    (directory / 'ai-reference.json').write_text(json.dumps(seed))
    return TestClient(app), directory


def edit_payload(client):
    state = client.get('/api/experiments/elbow-v5/annotations').json()
    return {key: state[key] for key in ('source_sha256', 'run_sha256', 'revision', 'frames')} | {
        'reviewer': '', 'complete': False, 'human_attestation': False}


def test_ai_reference_is_unconfirmed_and_distances_use_source_pixels(packet):
    client, directory = packet
    response = client.get('/api/experiments/elbow-v5/annotations')
    assert response.status_code == 200
    state = response.json()
    assert state['kind'] == 'ai' and not state['human_attestation']
    assert not any(f['confirmed'] for f in state['frames'])
    data = client.get('/api/experiments/elbow-v5').json()
    assert data['annotations'] == {'kind': 'ai', 'total': 2, 'visible': 2, 'confirmed': 0, 'reviewer': ''}
    assert data['references'][0]['distance_px'] == {'baseline': 0, 'v4': 48, 'v5': None}
    assert not data['measurement_approved'] and not data['production_promoted']
    assert not (directory / 'review.json').exists()
    image = client.get(state['frames'][0]['image_url'])
    assert image.status_code == 200 and image.content == b'test image 0'
    assert client.get('/api/experiments/elbow-v5/annotations/frames/99').status_code == 404


def test_draft_roundtrip_keeps_metadata_and_rejects_stale_writer(packet):
    client, directory = packet
    seed = (directory / 'ai-reference.json').read_bytes()
    edit = edit_payload(client)
    old = copy.deepcopy(edit)
    edit['frames'][0].update(xy=[250, 430], confirmed=True, note='Checked')
    edit['frames'][0]['image_sha256'] = 'client metadata must be ignored'
    edit['frames'][1].update(status='occluded', xy=None, uncertainty_px=None)
    result = client.put('/api/experiments/elbow-v5/annotations', json=edit)
    assert result.status_code == 200, result.text
    state = result.json()
    assert state['kind'] == 'draft' and not state['human_attestation']
    assert state['frames'][0]['xy'] == [250, 430] and state['frames'][0]['confirmed']
    assert state['frames'][0]['image_sha256'] == hashlib.sha256(b'test image 0').hexdigest()
    assert state['revision'] != old['revision']
    assert client.get('/api/experiments/elbow-v5/annotations').json() == state
    assert client.put('/api/experiments/elbow-v5/annotations', json=old).status_code == 409
    assert (directory / 'ai-reference.json').read_bytes() == seed
    data = client.get('/api/experiments/elbow-v5').json()
    assert len(data['references']) == 1 and data['references'][0]['kind'] == 'draft'


@pytest.mark.parametrize('missing', ['frame', 'reviewer', 'attestation'])
def test_completion_requires_each_human_confirmation(packet, missing):
    client, directory = packet
    edit = edit_payload(client)
    edit.update(complete=True, reviewer='Test reviewer', human_attestation=True)
    for frame in edit['frames']:
        frame['confirmed'] = True
    if missing == 'frame':
        edit['frames'][1]['confirmed'] = False
    elif missing == 'reviewer':
        edit['reviewer'] = '  '
    else:
        edit['human_attestation'] = False
    response = client.put('/api/experiments/elbow-v5/annotations', json=edit)
    assert response.status_code == 422
    assert not (directory / 'review.json').exists()


def test_completed_review_is_ai_assisted_and_does_not_approve_measurement(packet):
    client, directory = packet
    edit = edit_payload(client)
    edit.update(complete=True, reviewer='Test reviewer', human_attestation=True)
    for frame in edit['frames']:
        frame['confirmed'] = True
    edit['frames'][1].update(status='uncertain', xy=None, uncertainty_px=None)
    response = client.put('/api/experiments/elbow-v5/annotations', json=edit)
    assert response.status_code == 200, response.text
    assert response.json()['kind'] == 'human' and response.json()['human_attestation']
    saved = json.loads((directory / 'review.json').read_text())
    assert saved['assisted_by_ai'] and not saved['qualification_verified']
    assert saved['reviewed_at']
    data = client.get('/api/experiments/elbow-v5').json()
    assert data['annotations']['confirmed'] == 2
    assert data['references'][0]['kind'] == 'human'
    assert not data['measurement_approved'] and not data['production_promoted']


@pytest.mark.parametrize('change', [
    {'xy': [480, 20]}, {'xy': [-1, 20]}, {'xy': None}, {'uncertainty_px': None},
    {'uncertainty_px': 0}, {'status': 'occluded'}, {'status': 'uncertain'},
    {'status': 'unreviewed', 'xy': None, 'uncertainty_px': None, 'confirmed': True},
    {'index': 99},
])
def test_invalid_point_rejected_without_writing(packet, change):
    client, directory = packet
    edit = edit_payload(client)
    edit['frames'][0].update(change)
    assert client.put('/api/experiments/elbow-v5/annotations', json=edit).status_code == 422
    assert not (directory / 'review.json').exists()


@pytest.mark.parametrize('key', ['source_sha256', 'run_sha256'])
def test_wrong_source_or_run_cannot_save(packet, key):
    client, _ = packet
    edit = edit_payload(client)
    edit[key] = 'wrong source'
    assert client.put('/api/experiments/elbow-v5/annotations', json=edit).status_code == 409


def test_tampered_image_and_seed_are_rejected(packet):
    client, directory = packet
    (directory / 'frame-000.png').write_bytes(b'changed')
    assert client.get('/api/experiments/elbow-v5/annotations/frames/0').status_code == 409
    seed_path = directory / 'ai-reference.json'
    seed = json.loads(seed_path.read_text())
    seed['frames'][0]['confirmed'] = True
    seed_path.write_text(json.dumps(seed))
    assert client.get('/api/experiments/elbow-v5/annotations').status_code == 409
    assert client.get('/api/experiments/elbow-v5').status_code == 409


def test_summary_download_matches_preview_and_rejects_stale_revision(packet):
    client, _ = packet
    report = client.get('/api/experiments/elbow-v5').json()['summary']
    response = client.get('/api/experiments/elbow-v5/summary', params={'revision': report['reference_revision']})
    assert response.status_code == 200 and response.json() == report
    assert response.headers['content-disposition'].startswith('attachment; filename=')
    assert response.headers['cache-control'] == 'no-store'
    assert client.get('/api/experiments/elbow-v5/summary', params={'revision': 'stale'}).status_code == 409
