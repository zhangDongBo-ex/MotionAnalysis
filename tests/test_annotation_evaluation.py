from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.evaluate_pose_annotations import evaluate
from scripts.bidirectional_pose import fuse_frames
from backend.pose import largest_pose


def reference():
    return {'width': 100, 'height': 100, 'review_status': 'NOT_HUMAN_VERIFIED',
            'joint_indices': {'elbow': 0}, 'frames': [{'frame_index': 99, 't': 1.65, 'split': 'check',
            'elbow': {'xy': [50, 50], 'radius_px': 5}}]}


def test_uncertain_reference_distance_and_missing_observation_are_distinct():
    result = {'frames': [{'t': 1.65, 'landmarks': [[.53, .54, 0, .9]], 'quality': {'excluded': True}}]}
    point = evaluate(reference(), result)['points'][0]
    assert point['distance_px'] == 5
    assert point['outside_radius_px'] == 0
    assert point['quality_excluded'] is True  # don't hide errors by excluding poor frames
    result['frames'][0]['landmarks'] = None
    summary = evaluate(reference(), result)['summary']['all']['elbow']
    assert summary['points'] == 1 and summary['available'] == 0
    assert summary['mean_distance_px'] is None


def test_reference_requires_exact_time_alignment():
    with pytest.raises(ValueError, match='timestamp'):
        evaluate(reference(), {'frames': [{'t': 1.66667, 'landmarks': None}]})


def test_fusion_preserves_raw_observations_and_does_not_fill_gaps():
    forward = [{'t': 0, 'landmarks': [[.2, .3, .1, .8], [.1, .1, 0, .5]]}, {'t': 1, 'landmarks': None}]
    backward = [{'t': 0, 'landmarks': [[.4, .5, .9, .7], [.9, .9, 0, .9]]}, {'t': 1, 'landmarks': [[.4, .5, .9, .7]]}]
    original = deepcopy(forward)
    fused = fuse_frames(forward, backward)
    assert fused[0]['landmarks'][0] == [.3, .4, .1, .7]
    assert fused[0]['landmarks'][1] == forward[0]['landmarks'][1]
    assert fused[0]['fusion_joints'] == [0]
    assert fused[1]['landmarks'] is None
    assert forward == original
    backward[0]['t'] = .1
    with pytest.raises(ValueError, match='Timestamp'):
        fuse_frames(forward, backward)


def test_research_pose_selection_uses_body_scale_not_detector_order():
    def pose(scale):
        p = [SimpleNamespace(x=.5, y=.5) for _ in range(33)]
        for i in (11, 12): p[i] = SimpleNamespace(x=.5, y=.5-scale)
        return p
    small, large = pose(.05), pose(.3)
    assert largest_pose([small, large]) is large
    assert largest_pose([large, small]) is large
