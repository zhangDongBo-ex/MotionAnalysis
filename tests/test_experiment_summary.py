import copy

import pytest

from backend.experiment_summary import build_summary


def example():
    return {
        'id': 'test', 'source_sha256': 'source', 'run_sha256': 'run',
        'video': {'width': 100, 'height': 200, 'duration': .5},
        'annotations': {'kind': 'human', 'reviewer': 'Test', 'total': 4, 'visible': 3, 'confirmed': 4},
        'reference_provenance': {'revision': 'revision', 'reviewed_at': '2026-11-29T00:00:00Z'},
        'frames': [{'index': i, 't': i / 10, 'source_t': 10 + i / 10,
                    'review_valid': i not in (2, 3), 'reasons': ['overexposed'] if i in (2, 3) else [],
                    'variants': {v: [[.5, .5]] * 33 for v in ('baseline', 'v4', 'v5')}} for i in range(5)],
        'references': [{'index': i, 'xy': [50, 100], 'uncertainty_px': 5,
                        'distance_px': dict(zip(('baseline', 'v4', 'v5'), distances))}
                       for i, distances in enumerate([(10, 5, 5), (4, 6, 6), (3, 3, 3)])],
    }


def test_statistics_and_comparisons_use_the_same_available_pairs():
    data = example()
    original = copy.deepcopy(data)
    report = build_summary(data)
    assert report['variants']['baseline']['mean_px'] == pytest.approx(17 / 3)
    assert report['variants']['baseline']['median_px'] == 4
    assert report['variants']['baseline']['max_frame'] == 0
    assert report['variants']['v4']['within_uncertainty_count'] == 2
    assert report['variants']['v4']['comparison'] == {
        'paired_count': 3, 'mean_gain_px': 1, 'closer_frames': [0],
        'further_frames': [1], 'unchanged_frames': [2],
    }
    assert report['variants']['v5']['sample_count'] == 2
    assert report['variants']['v5']['comparison']['mean_gain_px'] == 1.5
    assert report['frames'][2]['distance_px']['v5'] is None
    assert report['frames'][2]['gain_px']['v5'] is None
    assert report['variants']['v5']['available_frames'] == 3
    assert report['unavailable_ranges'] == [
        {'first': 2, 'last': 3, 'start': .2, 'end': .4, 'reasons': ['overexposed']}]
    assert data == original


def test_no_references_and_missing_poses_have_no_fabricated_statistics():
    data = example()
    data['references'] = []
    for frame in data['frames']:
        frame['variants']['v4'] = None
    report = build_summary(data)
    assert report['reference_count'] == 0
    assert report['variants']['v4']['available_frames'] == 0
    for stats in report['variants'].values():
        assert stats['mean_px'] is None and stats['max_frame'] is None
        assert stats['sample_count'] == 0
    assert report['variants']['v4']['comparison']['mean_gain_px'] is None


def test_invalid_distances_and_missing_baseline_are_excluded_from_pairs():
    data = example()
    data['frames'][0]['variants']['baseline'] = None
    data['references'][1]['distance_px']['v4'] = float('nan')
    data['references'][2]['distance_px']['v4'] = -1
    report = build_summary(data)
    assert report['variants']['v4']['sample_count'] == 1
    assert report['variants']['v4']['comparison']['paired_count'] == 0
    assert report['variants']['v4']['comparison']['mean_gain_px'] is None


def test_small_numerical_changes_and_trailing_gaps():
    data = example()
    data['references'][0]['distance_px']['v4'] = 10.005
    data['frames'][4].update(review_valid=False, reasons=['recovery_unconfirmed'])
    report = build_summary(data)
    assert report['variants']['v4']['comparison']['unchanged_frames'] == [0, 2]
    assert report['unavailable_ranges'][0]['end'] == .5
    assert report['unavailable_ranges'][0]['last'] == 4
    assert report['unavailable_ranges'][0]['reasons'] == ['overexposed', 'recovery_unconfirmed']


@pytest.mark.parametrize('kind', ['ai', 'draft', 'human'])
def test_provenance_and_measurement_status_are_preserved(kind):
    data = example()
    data['annotations']['kind'] = kind
    report = build_summary(data)
    assert report['annotations']['kind'] == kind
    assert report['reference_revision'] == 'revision'
    assert report['source_sha256'] == 'source' and report['run_sha256'] == 'run'
    assert report['reviewed_at'] == '2026-11-29T00:00:00Z'
    assert not report['measurement_approved'] and not report['production_promoted']
