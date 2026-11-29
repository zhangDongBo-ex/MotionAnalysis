from copy import deepcopy

import pytest

from backend.pose_stabilization_v3 import stabilize_quiet_arm
from backend.pose_stabilization_v4 import stabilize_quiet_reversals


def observations(hand='right'):
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    rows = []
    for i in range(3):
        points = [[.5, .5, 0, 1] for _ in range(33)]
        for j, xy in {11: (.45, .3), 12: (.55, .3),
                      23: (.45, .5), 24: (.55, .5)}.items():
            points[j][:2] = xy
        # Torso is 200 px: elbow spreads 8 px, wrist reversal spreads 2 px.
        points[arm[1]][:2] = [.6 + i*.004, .35]
        points[arm[2]][:2] = [.6, .25 + (.002 if i == 1 else 0)]
        rows.append({'t': i/30, 'landmarks': points, 'angle': 90.,
                     'quality': {'excluded': False}})
    return rows, arm


@pytest.mark.parametrize('hand', ['right', 'left'])
def test_quiet_reversal_is_corrected_without_touching_fast_motion_or_source(hand):
    source, arm = observations(hand)
    saved = deepcopy(source)
    v3 = stabilize_quiet_arm(source, 1000, 1000, hand)
    result = stabilize_quiet_reversals(source, 1000, 1000, hand)
    assert not v3[1]['stabilization']['applied']
    assert result[1]['stabilization']['reversal_check']['applied_joints'] == [arm[2]]
    assert result[1]['landmarks'][arm[2]][:2] == source[0]['landmarks'][arm[2]][:2]
    assert result[1]['landmarks'][arm[1]] == source[1]['landmarks'][arm[1]]
    assert source == saved
    for a, b in zip(source, result):
        assert all(p[2:] == q[2:] for p, q in zip(a['landmarks'], b['landmarks']))
    assert result[0]['landmarks'] == source[0]['landmarks']
    assert result[-1]['landmarks'] == source[-1]['landmarks']


def test_weak_direction_change_during_motion_is_not_mistaken_for_reversal():
    source, arm = observations()
    for f, xy in zip(source, [(600, 250), (602, 250), (601.9, 251)]):
        f['landmarks'][arm[2]][:2] = [v/1000 for v in xy]
    result = stabilize_quiet_reversals(source, 1000, 1000)
    assert result[1]['stabilization']['reason'] == 'no_quiet_strong_reversal'
    assert result[1]['landmarks'] == source[1]['landmarks']


def test_large_turn_blocks_small_joint_corrections():
    source, arm = observations()
    source[2]['landmarks'][arm[1]][0] = .6
    source[1]['landmarks'][arm[1]][0] = .608
    result = stabilize_quiet_reversals(source, 1000, 1000)
    assert result[1]['stabilization']['reason'] == 'fast_joint_turn_or_jitter'
    assert result[1]['landmarks'] == source[1]['landmarks']


@pytest.mark.parametrize('problem', ['missing_angle', 'confidence', 'shape', 'gap', 'outer_motion'])
def test_new_rule_cannot_bypass_existing_guards(problem):
    source, arm = observations()
    if problem == 'missing_angle':
        source[1]['angle'] = None
    elif problem == 'confidence':
        source[0]['landmarks'][arm[2]][3] = .5
    elif problem == 'shape':
        source[2]['quality']['excluded'] = True
    elif problem == 'gap':
        source[2]['t'] = .3
    else:
        source[2]['landmarks'][arm[1]][0] = .62
    result = stabilize_quiet_reversals(source, 1000, 1000)
    assert all(not f['stabilization']['applied'] for f in result)
    assert all(a['landmarks'] == b['landmarks'] for a, b in zip(source, result))
    assert result[1]['angle'] == source[1]['angle']


def test_already_accepted_v3_windows_are_preserved():
    source, arm = observations()
    for f in source:
        f['landmarks'][arm[1]][0] = .6
    v3 = stabilize_quiet_arm(source, 1000, 1000)
    result = stabilize_quiet_reversals(source, 1000, 1000)
    assert v3[1]['stabilization']['applied']
    assert all(a['landmarks'] == b['landmarks'] for a, b in zip(v3, result))
