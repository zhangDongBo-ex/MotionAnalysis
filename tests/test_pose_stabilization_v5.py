from copy import deepcopy

import pytest

from backend.pose_stabilization_v3 import stabilize_quiet_arm
from backend.pose_stabilization_v4 import stabilize_quiet_reversals
from backend.pose_stabilization_v5 import stabilize_supported_reversals


def observations(hand='right'):
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    rows = []
    for i in range(5):
        points = [[.5, .5, 0, 1] for _ in range(33)]
        for j, xy in {11: (.45, .3), 12: (.55, .3),
                      23: (.45, .5), 24: (.55, .5)}.items():
            points[j][:2] = xy
        points[arm[1]][:2] = [.6+i*.004, .35]
        points[arm[2]][:2] = [.6, .25+(.002 if i == 2 else 0)]
        rows.append({'t': i/30, 'landmarks': points, 'angle': 90.,
                     'quality': {'excluded': False}})
    return rows, arm


@pytest.mark.parametrize('hand', ['right', 'left'])
def test_supported_single_joint_correction_preserves_source_and_other_components(hand):
    source, arm = observations(hand)
    saved = deepcopy(source)
    old = stabilize_quiet_reversals(source, 1000, 1000, hand)
    new = stabilize_supported_reversals(source, 1000, 1000, hand)
    assert new[2]['stabilization']['support_check']['accepted']
    assert new[2]['landmarks'] == old[2]['landmarks']
    assert new[2]['landmarks'][arm[2]][1] == .25
    assert source == saved
    for a, b in zip(source, new):
        for j, (p, q) in enumerate(zip(a['landmarks'], b['landmarks'])):
            assert p[2:] == q[2:]
            if j not in arm:
                assert p == q


def test_simultaneous_quiet_reversals_are_not_assumed_to_be_independent_jitter():
    source, arm = observations()
    source[2]['landmarks'][arm[0]][0] += .002
    old = stabilize_quiet_reversals(source, 1000, 1000)
    new = stabilize_supported_reversals(source, 1000, 1000)
    assert old[2]['stabilization']['reversal_check']['applied_joints'] == [arm[0], arm[2]]
    assert new[2]['stabilization']['reason'] == 'ambiguous_multi_joint_reversal'
    assert new[2]['landmarks'] == source[2]['landmarks']
    assert new[2]['stabilization']['reversal_check']['applied_joints'] == []


@pytest.mark.parametrize('trim', ['left', 'right'])
def test_incomplete_context_does_not_extrapolate_or_pad_endpoints(trim):
    source, _ = observations()
    source = source[1:] if trim == 'left' else source[:-1]
    index = 1 if trim == 'left' else 2
    old = stabilize_quiet_reversals(source, 1000, 1000)
    new = stabilize_supported_reversals(source, 1000, 1000)
    assert old[index]['stabilization']['applied']
    assert new[index]['stabilization']['reason'] == 'incomplete_five_frame_context'
    assert new[index]['landmarks'] == source[index]['landmarks']


@pytest.mark.parametrize('problem', ['angle', 'confidence', 'excluded', 'bounds', 'nan', 'torso', 'gap'])
def test_bad_outer_neighbor_cannot_support_fallback(problem):
    source, arm = observations()
    if problem == 'angle':
        source[0]['angle'] = None
    elif problem == 'confidence':
        source[0]['landmarks'][arm[2]][3] = .59
    elif problem == 'excluded':
        source[0]['quality']['excluded'] = True
    elif problem == 'bounds':
        source[0]['landmarks'][arm[2]][0] = 1.
    elif problem == 'nan':
        source[0]['landmarks'][arm[2]][1] = float('nan')
    elif problem == 'torso':
        source[0]['landmarks'][23][:2] = source[0]['landmarks'][11][:2]
        source[0]['landmarks'][24][:2] = source[0]['landmarks'][12][:2]
    else:
        source[0]['t'] = -.2
    old = stabilize_quiet_reversals(source, 1000, 1000)
    new = stabilize_supported_reversals(source, 1000, 1000)
    assert old[2]['stabilization']['applied']
    assert not new[2]['stabilization']['applied']
    assert new[2]['landmarks'] == source[2]['landmarks']


@pytest.mark.parametrize('outer_y,accepted', [(.254, True), (.25, True), (.24, False)])
def test_longer_context_vetoes_opposite_direction_but_neutral_is_allowed(outer_y, accepted):
    source, arm = observations()
    # Near neighbors propose moving y upward; outer neighbors can contradict it.
    for i in (1, 3):
        source[i]['landmarks'][arm[2]][1] = .254
    for i in (0, 4):
        source[i]['landmarks'][arm[2]][1] = outer_y
    result = stabilize_supported_reversals(source, 1000, 1000)
    assert result[2]['stabilization']['support_check']['accepted'] is accepted
    if not accepted:
        assert result[2]['stabilization']['reason'] == 'opposed_by_neighbor_median'
        assert result[2]['landmarks'] == source[2]['landmarks']


def test_previously_accepted_v3_windows_do_not_require_new_outer_neighbors():
    source, arm = observations()
    for f in source:
        f['landmarks'][arm[1]][0] = .6
    source[0]['angle'] = None
    old = stabilize_quiet_arm(source, 1000, 1000)
    new = stabilize_supported_reversals(source, 1000, 1000)
    assert old[2]['stabilization']['applied']
    assert all(a['landmarks'] == b['landmarks'] for a, b in zip(old, new))
    assert new[0]['angle'] is None
