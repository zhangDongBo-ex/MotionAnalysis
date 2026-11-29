import hashlib
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from backend.app import app
from backend import experiment_preview as preview


def test_missing_experiment_is_clear_and_does_not_affect_health(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, 'ROOT', tmp_path)
    client = TestClient(app, raise_server_exceptions=True)
    assert client.get('/api/experiments/elbow-v5').status_code == 404
    assert client.get('/api/experiments/elbow-v5/media').status_code == 404
    assert client.get('/api/health').status_code == 200


def test_mismatched_video_is_not_served(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, 'ROOT', tmp_path)
    path = tmp_path / preview.VIDEO
    path.parent.mkdir(parents=True); path.write_bytes(b'not the frozen video')
    assert TestClient(app).get('/api/experiments/elbow-v5/media').status_code == 409


@pytest.mark.skipif(not (preview.ROOT / preview.V5 / 'run.json').exists(), reason='Local frozen QA artifacts required')
def test_real_preview_preserves_all_versions_labels_gaps_and_readonly_scope(monkeypatch):
    from backend import store
    def no_write(*args, **kwargs):
        pytest.fail('Experiment preview must not write sessions or create jobs')
    monkeypatch.setattr(store, 'save_session', no_write)
    monkeypatch.setattr(store, 'create_job', no_write)
    client = TestClient(app)
    response = client.get('/api/experiments/elbow-v5')
    assert response.status_code == 200, response.text
    data = response.json()
    assert not data['measurement_approved'] and not data['production_promoted']
    assert len(data['frames']) == 94 and len(data['references']) == 15
    assert [f['index'] for f in data['frames'] if not f['review_valid']] == list(range(77, 94))
    for name, path in {'baseline': 'clear-teaching-v1/results', 'v4': 'elbow-candidate-v4', 'v5': 'elbow-candidate-v5'}.items():
        original = json.loads((preview.ROOT / f'data/qa/{path}/side-arm/candidate.json').read_text())['frames']
        for f, source in zip(data['frames'], original):
            assert f['variants'][name] == source['landmarks']
            assert f['t'] == source['t']
            assert f['elbow'] is None and f['wrist_height'] is None
    point = next(r for r in data['references'] if r['index'] == 76)
    assert point['xy'] == [612.5, 965.2]
    assert point['distance_px']['v5'] < point['distance_px']['v4']
    media = client.get(data['media_url'], headers={'Range': 'bytes=0-99'})
    assert media.status_code == 206 and len(media.content) == 100


def test_tampered_artifact_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, 'ROOT', tmp_path)
    directory = tmp_path / preview.V5; directory.mkdir(parents=True)
    (directory / 'receipt.json').write_text(json.dumps({'assets': {'manifest.json': hashlib.sha256(b'expected').hexdigest()}}))
    (directory / 'manifest.json').write_text('{}')
    assert TestClient(app).get('/api/experiments/elbow-v5').status_code == 409


@pytest.fixture
def rebuilt_packet(tmp_path, monkeypatch):
    monkeypatch.setattr(preview, 'ROOT', tmp_path)
    directory = tmp_path / preview.REBUILT
    directory.mkdir(parents=True)
    video = b'local rebuilt video bytes'
    video_hash = hashlib.sha256(video).hexdigest()
    (directory / 'video.mp4').write_bytes(video)
    manifest = {'schema': 'motion-rebuilt-elbow-v5-v1', 'video_sha256': video_hash}
    run = {'status': 'COMPLETED_PENDING_HUMAN_REVIEW'}
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    (directory / 'run.json').write_text(json.dumps(run))
    data = {
        'id': 'elbow-v5-rebuilt', 'provenance': {'kind': 'rebuilt'},
        'video': {'frame_count': 1}, 'frames': [{'index': 0}], 'references': [],
        'measurement_approved': False, 'production_promoted': False,
        'source_sha256': video_hash,
        'run_sha256': hashlib.sha256((directory / 'run.json').read_bytes()).hexdigest(),
    }
    (directory / 'preview.json').write_text(json.dumps(data))
    receipt = {'assets': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in directory.iterdir()}}
    (directory / 'receipt.json').write_text(json.dumps(receipt))
    return directory, data


def test_rebuilt_preview_fallback_and_video_range(rebuilt_packet, monkeypatch):
    from backend import store

    def no_write(*args, **kwargs):
        pytest.fail('Preview must remain read-only')

    monkeypatch.setattr(store, 'save_session', no_write)
    monkeypatch.setattr(store, 'create_job', no_write)
    _, data = rebuilt_packet
    client = TestClient(app)
    response = client.get('/api/experiments/elbow-v5')
    assert response.status_code == 200
    from backend.experiment_summary import build_summary
    assert response.json() == {**data, 'summary': build_summary(data)}
    media = client.get('/api/experiments/elbow-v5/media', headers={'Range': 'bytes=0-4'})
    assert media.status_code == 206 and media.content == b'local'


@pytest.mark.parametrize('name', ['preview.json', 'manifest.json', 'run.json'])
def test_rebuilt_tampered_metadata_is_rejected(rebuilt_packet, name):
    directory, _ = rebuilt_packet
    (directory / name).write_text('{}')
    client = TestClient(app)
    assert client.get('/api/experiments/elbow-v5').status_code == 409
    assert client.get('/api/experiments/elbow-v5/media').status_code == 409


def test_rebuilt_tampered_video_is_rejected(rebuilt_packet):
    directory, _ = rebuilt_packet
    (directory / 'video.mp4').write_bytes(b'other video')
    assert TestClient(app).get('/api/experiments/elbow-v5/media').status_code == 409


def test_frozen_receipt_takes_precedence_over_rebuilt_data(rebuilt_packet):
    directory = preview.ROOT / preview.V5
    directory.mkdir(parents=True)
    (directory / 'receipt.json').write_text('{}')
    assert TestClient(app).get('/api/experiments/elbow-v5').status_code == 409


def test_rebuilt_results_cannot_claim_measurement_approval(rebuilt_packet):
    directory, data = rebuilt_packet
    data['measurement_approved'] = True
    (directory / 'preview.json').write_text(json.dumps(data))
    receipt = json.loads((directory / 'receipt.json').read_text())
    receipt['assets']['preview.json'] = hashlib.sha256((directory / 'preview.json').read_bytes()).hexdigest()
    (directory / 'receipt.json').write_text(json.dumps(receipt))
    assert TestClient(app).get('/api/experiments/elbow-v5').status_code == 409
