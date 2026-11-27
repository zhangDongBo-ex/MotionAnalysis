import importlib
import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from backend import store
from backend.app import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(store, 'DATA', tmp_path / 'data')
    with TestClient(app) as client:
        yield client


def sample_session():
    session = {'id': 'test-record', 'video': {'duration': 10}, 'reference': None, 'last_job': None, 'clip': {'start': 0, 'end': 3, 'anchor': 1}}
    store.save_session(session)
    return session


@pytest.mark.parametrize('clip', [
    {'start': 3, 'end': 2, 'anchor': 2},
    {'start': 0, 'end': 2, 'anchor': 3},
    {'start': 0, 'end': 20, 'anchor': 3},
])
def test_rejects_invalid_clip(client, clip):
    sample_session()
    assert client.patch('/api/sessions/test-record', json={'clip': clip}).status_code == 422


def test_rejects_out_of_video_range_and_roi(client):
    sample_session()
    assert client.patch('/api/sessions/test-record', json={'clip': {'start': 8, 'end': 12, 'anchor': 9}}).status_code == 400
    assert client.patch('/api/sessions/test-record', json={'clip': {'start': 0, 'end': 2, 'anchor': 1}, 'roi': [-1, 0, 1, 1]}).status_code == 422


def test_edits_persist(client):
    sample_session()
    edit = {'clip': {'start': 1, 'end': 4, 'anchor': 2.5}, 'hand': 'left', 'notes': '观察抬肘'}
    assert client.patch('/api/sessions/test-record', json=edit).status_code == 200
    session = client.get('/api/sessions/test-record').json()
    assert session['notes'] == edit['notes']
    assert session['clip']['anchor'] == 2.5


def test_pose_model_persists_and_rejects_unknown_variant(client):
    sample_session()
    edit = {'clip': {'start': 1, 'end': 4, 'anchor': 2}, 'pose_model': 'heavy'}
    assert client.patch('/api/sessions/test-record', json=edit).json()['pose_model'] == 'heavy'
    assert client.get('/api/sessions/test-record').json()['pose_model'] == 'heavy'
    edit['pose_model'] = '../../other'
    assert client.patch('/api/sessions/test-record', json=edit).status_code == 422


def test_missing_selected_model_fails_before_queuing(client, tmp_path, monkeypatch):
    models = tmp_path / 'models'
    models.mkdir()
    (models / 'pose_landmarker_full.task').touch()
    monkeypatch.setattr(store, 'MODELS', models)
    sample_session()
    client.patch('/api/sessions/test-record', json={'clip': {'start': 0, 'end': 2, 'anchor': 1}, 'pose_model': 'heavy'})
    response = client.post('/api/sessions/test-record/analyse')
    assert response.status_code == 503
    assert '--variant heavy' in response.json()['detail']
    assert client.get('/api/health').json()['heavy_model_ready'] is False
    assert store.session_by_id('test-record')['last_job'] is None


def test_missing_records_and_unready_results(client):
    assert client.get('/api/sessions/missing').status_code == 404
    sample_session()
    assert client.get('/api/sessions/test-record/result').status_code == 404
    assert client.get('/api/sessions/test-record/media/reference').status_code == 404


def test_rejects_non_video_and_cleans_partial_upload(client):
    response = client.post('/api/sessions', files={'file': ('bad.txt', b'hello', 'text/plain')})
    assert response.status_code == 400
    assert client.get('/api/sessions').json() == []


def test_video_import_preview_range_and_reference(client, tmp_path):
    source = tmp_path / 'test.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'lavfi', '-i', 'color=c=green:s=320x240:r=30:d=1', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(source)], check=True)
    with source.open('rb') as file:
        response = client.post('/api/sessions', files={'file': ('测试视频.mp4', file, 'video/mp4')})
    assert response.status_code == 201, response.text
    session = response.json()
    assert session['video']['width'] == 320
    assert session['video']['fps'] == 30
    media = client.get(f"/api/sessions/{session['id']}/media/video", headers={'Range': 'bytes=0-99'})
    assert media.status_code == 206
    assert len(media.content) == 100
    with source.open('rb') as file:
        ref = client.post(f"/api/sessions/{session['id']}/reference", files={'file': ('示范.mp4', file, 'video/mp4')})
    assert ref.status_code == 200
    assert ref.json()['reference']['name'] == '示范.mp4'


def test_restart_marks_abandoned_jobs_failed(client):
    store.create_job('abandoned', 'none')
    with TestClient(app):
        assert store.job_by_id('abandoned')['status'] == 'failed'
