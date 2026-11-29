import copy
import json
import math
import shutil

import pytest
from fastapi.testclient import TestClient

from backend import arm_validation as validation
from backend.app import app


@pytest.fixture
def packet(tmp_path, monkeypatch):
    """Only isolated fixture files: never write to the user's pending review."""
    monkeypatch.setattr(validation, 'ROOT', tmp_path)
    folder = tmp_path / validation.DIRECTORY
    folder.mkdir(parents=True)
    (folder / 'video.mp4').write_bytes(b'test video')
    (folder / 'freeze.json').write_text('{}')
    frames = []
    for i in range(2):
        (folder / f'frame-{i:03d}.png').write_bytes(f'raw {i}'.encode())
        frames.append({'index': i, 't': i / 30, 'source_t': i / 30, 'confirmed': False, 'note': '',
                       'joints': {k: {'status': 'visible', 'xy': xy, 'uncertainty_px': 10}
                                  for k, xy in zip(validation.JOINTS, ([100, 100], [100, 200], [200, 200]))}})
    seed = {'schema': validation.SCHEMA, 'kind': 'ai', 'human_attestation': False,
            'source_sha256': validation.digest(folder / 'video.mp4'),
            'video': {'width': 720, 'height': 1280, 'frame_count': 2}, 'frames': frames,
            'source': {}, 'selection': {}, 'crop': [0, 0, 720, 1280], 'hand': 'right'}
    (folder / 'ai-reference.json').write_text(json.dumps(seed))
    run = {'source_sha256': seed['source_sha256'], 'ai_reference_sha256': validation.digest(folder / 'ai-reference.json'),
           'model': 'test model', 'model_sha256': 'test hash', 'frames': [
               {'t': i / 30, 'angle': 95 if i == 0 else None, 'joints': {
                   k: {'xy': xy, 'usable': i == 0} for k, xy in zip(validation.JOINTS, ([103, 104], [100, 200], [200, 200]))}}
               for i in range(2)]}
    (folder / 'result.json').write_text(json.dumps(run))
    (folder / 'receipt.json').write_text(json.dumps({'assets': {p.name: validation.digest(p) for p in folder.iterdir()}}))
    return TestClient(app), folder


URL = '/api/experiments/arm-validation'


@pytest.fixture
def diagnostic_packet(packet, monkeypatch):
    client, _ = packet
    relative = validation.Path('test-diagnostic')
    monkeypatch.setattr(validation, 'DIAGNOSTIC_DIRECTORIES', {'original': relative})
    directory = validation.ROOT / relative
    directory.mkdir()
    report = directory / 'report.html'
    report.write_text('<h1>fixed-reference diagnostic</h1>', encoding='utf-8')
    a_review = validation.dataset_directory('teaching-elbow-v1') / 'review.json'
    a_review.parent.mkdir(parents=True)
    a_review.write_bytes(b'fixed A reference')
    state = client.get(URL).json()
    manifest = {key: state[key] for key in ('dataset_id', 'revision', 'source_sha256', 'run_sha256')}
    manifest.update(comparison_sha256=None, a_review_sha256=validation.digest(a_review),
                    report_sha256=validation.digest(report))
    (directory / 'report-manifest.json').write_text(json.dumps(manifest))
    return client, directory, a_review


def test_diagnostic_report_is_read_only_and_disappears_after_review_changes(diagnostic_packet):
    client, _, _ = diagnostic_packet
    state = client.get(URL).json()
    link = state['diagnostic_report_url']
    response = client.get(link)
    assert response.status_code == 200 and 'fixed-reference diagnostic' in response.text
    assert response.headers['cache-control'] == 'no-store'
    assert "default-src 'none'" in response.headers['content-security-policy']
    edit = payload(client)
    edit['frames'][0]['note'] = 'new review revision'
    assert client.put(URL + '/annotations', json=edit).status_code == 200
    assert 'diagnostic_report_url' not in client.get(URL).json()
    assert client.get(link).status_code == 409


@pytest.mark.parametrize('change', ['report', 'other_review', 'comparison_run'])
def test_diagnostic_report_rejects_changed_assets_and_cross_run_binding(diagnostic_packet, change):
    client, directory, a_review = diagnostic_packet
    link = client.get(URL).json()['diagnostic_report_url']
    if change == 'report':
        (directory / 'report.html').write_text('changed content')
    elif change == 'other_review':
        a_review.write_bytes(b'new A reference')
    else:
        path = directory / 'report-manifest.json'
        manifest = json.loads(path.read_text())
        manifest['comparison_sha256'] = 'different model run'
        path.write_text(json.dumps(manifest))
    assert 'diagnostic_report_url' not in client.get(URL).json()
    assert client.get(link).status_code == 404


@pytest.mark.parametrize('change', ['edit', 'missing', 'unknown_dataset', 'malformed'])
def test_diagnostic_report_is_bound_to_supplemental_reviews(diagnostic_packet, change):
    client, directory, _ = diagnostic_packet
    dataset = 'teaching-arm-v4-extra'
    review = validation.dataset_directory(dataset) / 'review.json'
    review.parent.mkdir(parents=True)
    review.write_bytes(b'completed supplemental review')
    path = directory / 'report-manifest.json'
    manifest = json.loads(path.read_text())
    manifest['referenced_review_sha256'] = {dataset: validation.digest(review)}
    path.write_text(json.dumps(manifest))
    link = client.get(URL).json()['diagnostic_report_url']
    assert client.get(link).status_code == 200
    if change == 'edit':
        review.write_bytes(b'new supplemental reference')
    elif change == 'missing':
        review.unlink()
    else:
        manifest['referenced_review_sha256'] = ({'unknown': validation.digest(review)}
                                               if change == 'unknown_dataset' else [])
        path.write_text(json.dumps(manifest))
    assert 'diagnostic_report_url' not in client.get(URL).json()
    assert client.get(link).status_code == 404


def payload(client):
    data = client.get(URL).json()
    return {k: data[k] for k in ('source_sha256', 'run_sha256', 'revision', 'frames')} | {
        'reviewer': '', 'complete': False, 'human_attestation': False}


def test_ai_summary_counts_missing_predictions_without_zero_error(packet):
    client, folder = packet
    response = client.get(URL)
    assert response.status_code == 200
    state = response.json()
    assert state['kind'] == 'ai' and not state['human_attestation']
    assert state['summary']['confirmed'] == 0
    assert state['summary']['provisional'] and not state['summary']['measurement_approved']
    assert state['summary']['joints']['shoulder'] == {
        'count': 1, 'mean': 5, 'median': 5, 'max': 5, 'reference_visible': 2, 'within_subjective_radius': 1}
    assert state['summary']['angle'] == {'count': 1, 'mean': 5, 'median': 5, 'max': 5, 'signed_mean': 5}
    assert state['summary']['comparisons'][1]['angle_error'] is None
    assert not (folder / 'review.json').exists()
    assert client.get(state['frames'][0]['image_url']).content == b'raw 0'
    assert client.get(URL + '/frames/99').status_code == 404
    assert client.get(URL + '/media', headers={'Range': 'bytes=0-3'}).status_code == 206


def test_draft_roundtrip_preserves_images_rejects_stale_writes_and_updates_summary(packet):
    client, folder = packet
    edit = payload(client); stale = copy.deepcopy(edit)
    original = (folder / 'ai-reference.json').read_bytes()
    edit['frames'][0]['joints']['wrist'] = {'status': 'occluded', 'xy': None, 'uncertainty_px': None}
    edit['frames'][0]['image_url'] = 'untrusted'
    edit['frames'][0]['confirmed'] = True
    response = client.put(URL + '/annotations', json=edit)
    assert response.status_code == 200, response.text
    state = response.json()
    assert state['kind'] == 'draft' and state['summary']['confirmed'] == 1
    assert state['summary']['angle']['count'] == 0 and state['summary']['angle']['mean'] is None
    assert state['frames'][0]['image_url'] == URL + '/frames/0'
    assert client.get(URL).json() == state
    assert client.put(URL + '/annotations', json=stale).status_code == 409
    assert (folder / 'ai-reference.json').read_bytes() == original


@pytest.mark.parametrize('missing', ['confirmation', 'reviewer', 'attestation'])
def test_completion_requires_user_confirmation(packet, missing):
    client, folder = packet
    edit = payload(client)
    edit.update(reviewer='Test reviewer', complete=True, human_attestation=True)
    for frame in edit['frames']:
        frame['confirmed'] = True
    if missing == 'confirmation': edit['frames'][1]['confirmed'] = False
    if missing == 'reviewer': edit['reviewer'] = '   '
    if missing == 'attestation': edit['human_attestation'] = False
    assert client.put(URL + '/annotations', json=edit).status_code == 422
    assert not (folder / 'review.json').exists()


def test_complete_updates_human_summary_export_and_can_reopen_as_draft(packet):
    client, _ = packet
    edit = payload(client)
    edit.update(reviewer='Test reviewer', complete=True, human_attestation=True)
    for frame in edit['frames']: frame['confirmed'] = True
    response = client.put(URL + '/annotations', json=edit)
    assert response.status_code == 200, response.text
    state = response.json()
    assert state['kind'] == 'human' and state['human_attestation']
    assert not state['summary']['provisional'] and not state['summary']['measurement_approved']
    export = client.get(URL + '/summary', params={'revision': state['revision']})
    assert export.status_code == 200 and export.json() == state
    assert 'attachment' in export.headers['content-disposition']
    assert client.get(URL + '/summary', params={'revision': edit['revision']}).status_code == 409
    reopened = payload(client)
    reopened['frames'][0]['confirmed'] = False
    assert client.put(URL + '/annotations', json=reopened).json()['kind'] == 'draft'


@pytest.mark.parametrize('invalid', ['frame', 'joint', 'bounds', 'radius', 'status', 'unreviewed', 'source', 'run'])
def test_invalid_edits_are_rejected(packet, invalid):
    client, folder = packet
    edit = payload(client)
    frame = edit['frames'][0]; point = frame['joints']['shoulder']
    if invalid == 'frame': edit['frames'].pop()
    if invalid == 'joint': frame['joints'].pop('wrist')
    if invalid == 'bounds': point['xy'] = [720, 10]
    if invalid == 'radius': point['uncertainty_px'] = None
    if invalid == 'status': point['status'] = 'occluded'
    if invalid == 'unreviewed':
        point.update(status='unreviewed', xy=None, uncertainty_px=None)
        frame['confirmed'] = True
    if invalid == 'source': edit['source_sha256'] = 'wrong'
    if invalid == 'run': edit['run_sha256'] = 'wrong'
    assert client.put(URL + '/annotations', json=edit).status_code == (409 if invalid in ('source', 'run') else 422)
    assert not (folder / 'review.json').exists()


@pytest.mark.parametrize('asset', ['video.mp4', 'frame-000.png', 'ai-reference.json', 'result.json'])
def test_corrupt_assets_fail_closed(packet, asset):
    client, folder = packet
    (folder / asset).write_bytes(b'changed')
    assert client.get(URL).status_code == 409


def test_pixel_angle_and_degenerate_references():
    assert validation.angle([[0, 100], [0, 0], [100, 0]]) == pytest.approx(90)
    assert validation.angle([[100, 200], [100, 100], [200, 100]]) == pytest.approx(90)
    assert validation.angle([[0, 0], [100, 0], [200, 0]]) == pytest.approx(180)
    assert validation.angle([[0, 0], [0, 0], [200, 0]]) is None
    assert validation.angle([None, [0, 0], [200, 0]]) is None
    assert math.isfinite(validation.angle([[720, 1280], [0, 0], [720, 1280]]))


def add_comparison(folder):
    target = folder.parent / 'arm-validation-heavy-v1'
    target.mkdir()
    baseline = json.loads((folder / 'result.json').read_text())
    run = copy.deepcopy(baseline)
    run.update(schema='motion-arm-heavy-comparison-v1', model='Heavy test',
               baseline_run_sha256=validation.digest(folder / 'result.json'),
               measurement_approved=False, production_promoted=False, evaluation_scope='same clip')
    run['frames'][0]['angle'] = 92
    run['frames'][1]['angle'] = 90
    (target / 'diagnostic-input.json').write_text('{}')
    (target / 'result.json').write_text(json.dumps(run))
    refresh_comparison_receipt(target)
    return target


def refresh_comparison_receipt(target):
    (target / 'receipt.json').write_text(json.dumps({'assets': {
        name: validation.digest(target / name) for name in ('result.json', 'diagnostic-input.json')}}))


def test_comparison_preserves_review_binding_and_uses_common_valid_frames(packet):
    client, folder = packet
    before = client.get(URL).json()
    add_comparison(folder)
    state = client.get(URL).json()
    assert state['revision'] == before['revision'] and state['run_sha256'] == before['run_sha256']
    assert state['summary'] == before['summary']
    assert state['enhanced']['summary']['angle']['count'] == 2
    assert state['enhanced']['summary']['angle']['mean'] == 1
    paired = state['enhanced']['paired_angle_comparison']
    assert paired['count'] == 1 and paired['mean_gain'] == 3
    assert paired['improved'] == [{'index': 0, 'before': 5, 'after': 2, 'gain': 3}]
    assert not paired['worsened'] and not paired['unchanged']
    # Edits still use the original source/run identity; both comparisons recalculate.
    edit = payload(client)
    edit['frames'][0]['joints']['wrist'] = {'status': 'occluded', 'xy': None, 'uncertainty_px': None}
    saved = client.put(URL + '/annotations', json=edit).json()
    assert saved['summary']['angle']['count'] == 0
    assert saved['enhanced']['summary']['angle']['count'] == 1
    assert saved['enhanced']['paired_angle_comparison']['count'] == 0
    assert saved['enhanced']['paired_angle_comparison']['mean_gain'] is None
    assert saved['run_sha256'] == before['run_sha256']


@pytest.mark.parametrize('problem', ['source', 'baseline', 'time', 'frames', 'approval', 'corrupt'])
def test_comparison_rejects_mismatch_and_corruption(packet, problem):
    client, folder = packet
    target = add_comparison(folder)
    run = json.loads((target / 'result.json').read_text())
    if problem == 'source': run['source_sha256'] = 'other video'
    if problem == 'baseline': run['baseline_run_sha256'] = 'other run'
    if problem == 'time': run['frames'][0]['t'] += .03
    if problem == 'frames': run['frames'].pop()
    if problem == 'approval': run['measurement_approved'] = True
    (target / 'result.json').write_text(json.dumps(run))
    if problem != 'corrupt': refresh_comparison_receipt(target)
    else: (target / 'diagnostic-input.json').write_text('changed')
    assert client.get(URL).status_code == 409


def test_export_checks_both_review_and_comparison_versions(packet):
    client, folder = packet
    add_comparison(folder)
    state = client.get(URL).json()
    params = {'revision': state['revision'], 'comparison': state['enhanced']['run_sha256']}
    response = client.get(URL + '/summary', params=params)
    assert response.status_code == 200 and response.json() == state
    params['comparison'] = 'stale run'
    assert client.get(URL + '/summary', params=params).status_code == 409


def teaching_packet(folder, dataset):
    target = validation.ROOT / validation.DATASETS[dataset]['directory']
    shutil.copytree(folder, target)
    seed = json.loads((target / 'ai-reference.json').read_text())
    seed['dataset_id'] = dataset
    (target / 'ai-reference.json').write_text(json.dumps(seed))
    run = json.loads((target / 'result.json').read_text())
    run['ai_reference_sha256'] = validation.digest(target / 'ai-reference.json')
    (target / 'result.json').write_text(json.dumps(run))
    (target / 'receipt.json').write_text(json.dumps({'assets': {
        p.name: validation.digest(p) for p in target.iterdir() if p.name != 'receipt.json'}}))
    return target


def test_teaching_reviews_are_isolated_and_catalog_progress_updates(packet):
    client, folder = packet
    first, second = list(validation.TEACHING_DATASETS)
    a = teaching_packet(folder, first)
    b = teaching_packet(folder, second)
    original = client.get(URL).json()
    catalog = client.get(URL + '/datasets').json()
    assert catalog['default_id'] == first
    assert sum(row['available'] for row in catalog['datasets']) == 3
    params = {'dataset': first}
    state = client.get(URL, params=params).json()
    assert state['dataset_id'] == first and state['enhanced'] is None
    assert client.get(state['frames'][0]['image_url']).content == b'raw 0'
    assert client.get(state['media_url'], headers={'Range': 'bytes=0-3'}).status_code == 206
    edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
    edit.update(reviewer='Fixture reviewer', complete=True, human_attestation=True)
    for row in edit['frames']: row['confirmed'] = True
    # An otherwise valid request must not be accepted by another dataset endpoint.
    assert client.put(URL + '/annotations', params={'dataset': second}, json=edit).status_code == 409
    assert client.put(URL + '/annotations', json=edit).status_code == 409
    response = client.put(URL + '/annotations', params=params, json=edit)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved['kind'] == 'human' and saved['summary']['confirmed'] == 2
    assert (a / 'review.json').exists() and not (b / 'review.json').exists()
    assert not (folder / 'review.json').exists()
    assert client.get(URL).json() == original
    assert client.get(URL, params={'dataset': second}).json()['kind'] == 'ai'
    assert client.get(URL + '/datasets').json()['default_id'] == second
    export = client.get(URL + '/summary', params={**params, 'revision': saved['revision']})
    assert export.status_code == 200 and export.json() == saved
    assert first in export.headers['content-disposition']
    assert client.get(URL + '/summary', params={'dataset': second, 'revision': saved['revision']}).status_code == 409
    assert client.put(URL + '/annotations', params=params, json=edit).status_code == 409


@pytest.mark.parametrize('endpoint', ['', '/media', '/frames/0', '/summary'])
def test_dataset_names_are_allowlisted(packet, endpoint):
    client, _ = packet
    assert client.get(URL + endpoint, params={'dataset': '../../outside', 'revision': 'x'}).status_code == 404


def test_original_heavy_comparison_does_not_leak_into_new_dataset(packet):
    client, folder = packet
    add_comparison(folder)
    dataset = next(iter(validation.TEACHING_DATASETS))
    target = teaching_packet(folder, dataset)
    assert client.get(URL).json()['enhanced'] is not None
    assert client.get(URL, params={'dataset': dataset}).json()['enhanced'] is None
    # A copied human review from the old dataset must be rejected even if source bytes match.
    state = client.get(URL, params={'dataset': dataset}).json()
    (target / 'review.json').write_text(json.dumps({'schema': validation.SCHEMA,
        'dataset_id': 'original', 'source_sha256': state['source_sha256'], 'run_sha256': state['run_sha256'],
        'kind': 'draft', 'human_attestation': False, 'reviewer': '', 'frames': state['frames']}))
    assert client.get(URL, params={'dataset': dataset}).status_code == 409
    catalog = client.get(URL + '/datasets').json()
    assert next(row for row in catalog['datasets'] if row['id'] == dataset)['available'] is False


def test_source_timing_rejects_shift_and_dropped_frames():
    from scripts.prepare_teaching_validation import verify_timestamps
    # Native irregular intervals must survive without replacing times by index / average fps.
    verify_timestamps([75.0, 75.033333, 75.1], [0.0, .033333, .1])
    with pytest.raises(ValueError):
        verify_timestamps([75.0, 75.033333, 75.1], [0.0, .033333, .066667])
    with pytest.raises(ValueError):
        verify_timestamps([75.0, 75.033333, 75.1], [0.0, .1])


def test_teaching_heavy_must_bind_its_own_baseline_and_export(packet):
    client, folder = packet
    old_comparison = add_comparison(folder)
    dataset = next(iter(validation.TEACHING_DATASETS))
    target = teaching_packet(folder, dataset)
    new_comparison = validation.ROOT / validation.TEACHING_DATASETS[dataset]['comparison']
    shutil.copytree(old_comparison, new_comparison)
    params = {'dataset': dataset}
    assert client.get(URL, params=params).status_code == 409
    run = json.loads((new_comparison / 'result.json').read_text())
    run['baseline_run_sha256'] = validation.digest(target / 'result.json')
    (new_comparison / 'result.json').write_text(json.dumps(run))
    refresh_comparison_receipt(new_comparison)
    original = client.get(URL).json()
    state = client.get(URL, params=params).json()
    edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
    edit['frames'][0]['joints']['wrist'] = {'status': 'uncertain', 'xy': None, 'uncertainty_px': None}
    response = client.put(URL + '/annotations', params=params, json=edit)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved['summary']['angle']['count'] == 0
    assert saved['enhanced']['summary']['angle']['count'] == 1
    export = client.get(URL + '/summary', params={**params, 'revision': saved['revision'], 'comparison': saved['enhanced']['run_sha256']})
    assert export.status_code == 200 and export.json() == saved
    assert client.get(URL).json() == original


def test_supplemental_candidate_review_keeps_original_reviews_and_recalculates_both_versions(packet):
    client, folder = packet
    original_before = client.get(URL).json()
    old_comparison = add_comparison(folder)
    dataset, other = list(validation.SUPPLEMENTAL_DATASETS)
    target = teaching_packet(folder, dataset)
    teaching_packet(folder, other)
    comparison = validation.ROOT / validation.DATASETS[dataset]['comparison']
    shutil.copytree(old_comparison, comparison)
    run = json.loads((comparison / 'result.json').read_text())
    run['baseline_run_sha256'] = validation.digest(target / 'result.json')
    (comparison / 'result.json').write_text(json.dumps(run))
    refresh_comparison_receipt(comparison)
    params = {'dataset': dataset}
    state = client.get(URL, params=params).json()
    assert state['comparison_labels'] == {'baseline': '稳定候选 v3', 'comparison': '稳定候选 v4'}
    assert state['kind'] == 'ai' and state['summary']['confirmed'] == 0
    assert client.get(URL + '/datasets').json()['default_id'] == dataset
    edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
    edit['frames'][0]['joints']['wrist']['xy'] = [200, 210]
    for frame in edit['frames']:
        frame['confirmed'] = True
    edit.update(reviewer='Fixture reviewer', complete=True, human_attestation=True)
    # Cross-package requests cannot overwrite a second supplemental review.
    assert client.put(URL + '/annotations', params={'dataset': other}, json=edit).status_code == 409
    response = client.put(URL + '/annotations', params=params, json=edit)
    assert response.status_code == 200, response.text
    saved = response.json()
    assert saved['kind'] == 'human' and saved['summary']['confirmed'] == 2
    assert not saved['summary']['provisional'] and not saved['enhanced']['summary']['provisional']
    assert saved['summary']['angle'] != state['summary']['angle']
    assert saved['enhanced']['summary']['angle'] != state['enhanced']['summary']['angle']
    assert client.get(URL + '/datasets').json()['default_id'] == other
    assert not (folder / 'review.json').exists()
    assert client.get(URL).json()['summary'] == original_before['summary']
    assert client.get(URL, params={'dataset': other}).json()['summary']['confirmed'] == 0
    export = client.get(URL + '/summary', params={**params, 'revision': saved['revision'],
                       'comparison': saved['enhanced']['run_sha256']})
    assert export.json() == saved


def test_existing_dataset_labels_are_not_replaced_by_candidate_labels(packet):
    client, folder = packet
    dataset = next(iter(validation.TEACHING_DATASETS))
    teaching_packet(folder, dataset)
    assert 'comparison_labels' not in client.get(URL, params={'dataset': dataset}).json()
    assert 'comparison_labels' not in client.get(URL).json()


def test_frozen_holdout_review_remains_separate_and_recalculates_after_attestation(packet):
    client, folder = packet
    old = client.get(URL).json()
    old_comparison = add_comparison(folder)
    dataset = next(iter(validation.HOLDOUT_DATASETS))
    target = teaching_packet(folder, dataset)
    comparison = validation.ROOT / validation.DATASETS[dataset]['comparison']
    shutil.copytree(old_comparison, comparison)
    run = json.loads((comparison / 'result.json').read_text())
    run['baseline_run_sha256'] = validation.digest(target / 'result.json')
    (comparison / 'result.json').write_text(json.dumps(run))
    refresh_comparison_receipt(comparison)
    frozen_runs = [validation.digest(p / 'result.json') for p in (target, comparison)]
    params = {'dataset': dataset}
    state = client.get(URL, params=params).json()
    assert state['kind'] == 'ai' and state['summary']['confirmed'] == 0
    assert state['review_protocol'] == 'predeclared_holdout'
    assert state['comparison_labels']['comparison'] == '冻结稳定候选 v5'
    assert client.get(URL + '/datasets').json()['default_id'] == dataset
    edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
    edit['frames'][0]['joints']['wrist'] = {'status': 'uncertain', 'xy': None, 'uncertainty_px': None}
    for f in edit['frames']:
        f['confirmed'] = True
    draft = client.put(URL + '/annotations', params=params, json=edit).json()
    assert draft['kind'] == 'draft' and draft['human_attestation'] is False
    assert draft['review_protocol'] == 'predeclared_holdout'
    # Confirmation of every frame is not itself a final human attestation.
    edit.update(revision=draft['revision'], complete=True, reviewer='Fixture reviewer', human_attestation=False)
    assert client.put(URL + '/annotations', params=params, json=edit).status_code == 422
    edit['human_attestation'] = True
    response = client.put(URL + '/annotations', params=params, json=edit)
    assert response.status_code == 200
    saved = response.json()
    assert saved['kind'] == 'human' and not saved['enhanced']['summary']['provisional']
    assert saved['summary']['angle']['count'] == 0
    assert saved['enhanced']['summary']['angle']['count'] == 1
    exported = client.get(URL + '/summary', params={**params, 'revision': saved['revision'],
                          'comparison': saved['enhanced']['run_sha256']})
    assert exported.status_code == 200 and exported.json() == saved
    assert frozen_runs == [validation.digest(p / 'result.json') for p in (target, comparison)]
    assert not (folder / 'review.json').exists()
    assert client.get(URL).json()['summary'] == old['summary']


@pytest.mark.parametrize('dataset', list(validation.DIAGNOSTIC_DATASETS))
def test_posthoc_reference_review_cannot_overwrite_completed_holdout_or_frozen_runs(packet, dataset):
    client, folder = packet
    old_comparison = add_comparison(folder)
    parent = next(iter(validation.HOLDOUT_DATASETS))
    targets = {name: teaching_packet(folder, name) for name in (parent, *validation.DIAGNOSTIC_DATASETS)}
    target = targets[dataset]
    # A single-frame re-review keeps the complete frozen two-frame fixture run.
    seed = json.loads((target / 'ai-reference.json').read_text())
    seed['frames'] = seed['frames'][:1]
    (target / 'ai-reference.json').write_text(json.dumps(seed))
    run = json.loads((target / 'result.json').read_text())
    run['ai_reference_sha256'] = validation.digest(target / 'ai-reference.json')
    (target / 'result.json').write_text(json.dumps(run))
    (target / 'receipt.json').write_text(json.dumps({'assets': {
        p.name: validation.digest(p) for p in target.iterdir() if p.name != 'receipt.json'}}))
    comparisons = {}
    for name, directory in targets.items():
        comparison = validation.ROOT / validation.DATASETS[name]['comparison']
        shutil.copytree(old_comparison, comparison)
        run = json.loads((comparison / 'result.json').read_text())
        run['baseline_run_sha256'] = validation.digest(directory / 'result.json')
        (comparison / 'result.json').write_text(json.dumps(run))
        refresh_comparison_receipt(comparison)
        comparisons[name] = comparison
    completed = {}
    for name in targets:
        if name == dataset:
            continue
        state = client.get(URL, params={'dataset': name}).json()
        edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
        for frame in edit['frames']:
            frame['confirmed'] = True
        edit.update(reviewer='Original fixture reviewer', complete=True, human_attestation=True)
        response = client.put(URL + '/annotations', params={'dataset': name}, json=edit)
        assert response.status_code == 200
        completed[name] = response.json()
    protected = {p: validation.digest(p) for p in [*(targets[name] / 'review.json' for name in completed),
        *(directory / 'result.json' for directory in [*targets.values(), *comparisons.values()])]}
    state = client.get(URL, params={'dataset': dataset}).json()
    assert state['review_protocol'] == 'posthoc_reference_audit'
    assert state['kind'] == 'ai' and state['summary']['sample_count'] == 1
    assert state['summary']['confirmed'] == 0 and not state['human_attestation']
    assert client.get(URL + '/datasets').json()['default_id'] == dataset
    edit = {key: state[key] for key in ('dataset_id', 'source_sha256', 'run_sha256', 'revision', 'frames')}
    edit['frames'][0]['joints']['elbow'] = {'status': 'uncertain', 'xy': None, 'uncertainty_px': None}
    edit['frames'][0]['confirmed'] = True
    edit.update(reviewer='Diagnostic fixture reviewer', complete=True, human_attestation=True)
    for name in completed:
        assert client.put(URL + '/annotations', params={'dataset': name}, json=edit).status_code == 409
    response = client.put(URL + '/annotations', params={'dataset': dataset}, json=edit)
    assert response.status_code == 200
    saved = response.json()
    assert saved['kind'] == 'human' and saved['summary']['confirmed'] == 1
    # Uncertain elbow excludes the reference angle, never turns it into zero error.
    for summary in (saved['summary'], saved['enhanced']['summary']):
        assert summary['angle']['count'] == 0 and summary['angle']['mean'] is None
        assert summary['joints']['elbow']['count'] == 0
    assert client.put(URL + '/annotations', params={'dataset': dataset}, json=edit).status_code == 409
    for name, before in completed.items():
        assert client.get(URL, params={'dataset': name}).json() == before
    assert all(validation.digest(path) == expected for path, expected in protected.items())
    exported = client.get(URL + '/summary', params={'dataset': dataset, 'revision': saved['revision'],
        'comparison': saved['enhanced']['run_sha256']})
    assert exported.status_code == 200 and exported.json() == saved
