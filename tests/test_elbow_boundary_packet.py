"""Synthetic fixtures only; never create an attested file in the real packet."""
from copy import deepcopy
import pytest
from scripts.elbow_boundary_review import compare
from scripts.evaluate_side_elbow_review import validate


def sample():
    template = dict(schema='test', packet_id='test-boundary', joint_id=14,
        joint_name='right elbow', source_url='test', source_sha256='clip',
        selection_manifest_sha256='manifest', frames=[dict(index=i, source_t=i/30,
        image=f'{i}.png', image_sha256=str(i), width=100, height=100,
        status='unreviewed', xy=None) for i in [3, 4, 25]])
    labels = deepcopy(template)
    labels.update(status='HUMAN_REVIEWED', human_attestation=True,
        reviewer=dict(name='SYNTHETIC TEST ONLY', kind='human', qualification_verified=False,
                      reviewed_at='2026-11-26T00:00:00Z'))
    for f in labels['frames']: f.update(status='visible', xy=[50., 50.])
    return template, labels


@pytest.mark.parametrize('mutation', ['packet', 'frame', 'image', 'attestation', 'draft', 'nan', 'bounds', 'unknown_with_xy', 'unreviewed', 'qualification'])
def test_rejects_mismatched_or_unattested_labels(mutation):
    template, labels = sample()
    if mutation == 'packet': labels['packet_id'] = 'old-two-points'
    elif mutation == 'frame': labels['frames'][0]['index'] = 18
    elif mutation == 'image': labels['frames'][0]['image_sha256'] = 'changed'
    elif mutation == 'attestation': labels['human_attestation'] = False
    elif mutation == 'draft': labels['status'] = 'DRAFT'
    elif mutation == 'nan': labels['frames'][0]['xy'][0] = float('nan')
    elif mutation == 'bounds': labels['frames'][0]['xy'][0] = 100
    elif mutation == 'unknown_with_xy': labels['frames'][0]['status'] = 'uncertain'
    elif mutation == 'unreviewed': labels['frames'][0].update(status='unreviewed', xy=None)
    elif mutation == 'qualification': labels['reviewer']['qualification_verified'] = True
    with pytest.raises(ValueError): validate(labels, template)


def test_paired_comparison_excludes_unknown_and_missing_predictions():
    template, labels = sample()
    labels['frames'][1].update(status='uncertain', xy=None)
    validate(labels, template)
    frames = [dict(landmarks=[[.5, .5, 0, .2] for _ in range(33)]) for _ in range(26)]
    models = {k: deepcopy(frames) for k in ['baseline', 'v1', 'v2']}
    models['baseline'][3]['landmarks'][14][0] = .6
    models['v1'][3]['landmarks'][14][0] = .55
    models['v2'][25]['landmarks'] = None
    report = compare(labels, models)
    s = report['summary']['all']
    assert s['visible'] == 2 and s['paired_count'] == 1
    assert s['mean_distance_px'] == pytest.approx(dict(baseline=10, v1=5, v2=0))
    assert report['summary']['previous_reversal']['mean_distance_px']['v2'] is None
    assert report['frames'][1]['distance_px'] == dict(baseline=None, v1=None, v2=None)
    assert s['v2_minus_baseline_px'][0]['delta'] == pytest.approx(-10)
    assert report['production_promoted'] is False


def test_all_unobservable_has_no_accuracy_number():
    template, labels = sample()
    for f in labels['frames']: f.update(status='occluded', xy=None)
    validate(labels, template)
    models = {k: [dict(landmarks=None) for _ in range(26)] for k in ['baseline', 'v1', 'v2']}
    result = compare(labels, models)
    assert result['summary']['all']['paired_count'] == 0
    assert all(v is None for v in result['summary']['all']['mean_distance_px'].values())
