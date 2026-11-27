from copy import deepcopy

import pytest

from backend.metrics import measure
from backend.quality import assess_sequence


def pose(t, hand='right'):
    p = [[.5, .5, 0, 1] for _ in range(33)]
    for i, xy in {11: (.45, .3), 12: (.55, .3), 23: (.45, .5), 24: (.55, .5),
                  13: (.4, .35), 14: (.6, .35), 15: (.4, .25), 16: (.6, .25)}.items():
        p[i][:2] = xy
    return {'t': t, 'landmarks': p}


def measured(frames, anchor=0):
    return measure(frames, {'width': 1000, 'height': 1000, 'fps': 60},
                   {'start': frames[0]['t'], 'end': frames[-1]['t'], 'anchor': anchor}, 'right')


def test_startup_collapsed_pose_is_excluded_from_both_metrics_and_anchor():
    frames = [pose(i / 60) for i in range(10)]
    # Entire body shrinks together, so single-frame limb ratios still look normal.
    for p in frames[0]['landmarks']:
        p[:2] = [.5 + (p[0] - .5) * .3, .5 + (p[1] - .5) * .3]
    original = deepcopy(frames[0]['landmarks'])
    result = measured(frames)
    assert frames[0]['quality']['issues'][0]['code'] == 'shape_scale'
    assert result['series'][0] == {'t': 0, 'elbow': None, 'wrist_height': None}
    assert result['anchor_elbow'] is None  # no borrowing the next good sample
    assert result['coverage'] == .9
    assert result['wrist_height_range'] == 0
    assert frames[0]['landmarks'] == original


@pytest.mark.parametrize('fps', [30, 60])
@pytest.mark.parametrize('hand,wrist', [('right', 16), ('left', 15)])
def test_isolated_joint_jump_and_recovery(fps, hand, wrist):
    frames = [pose(i / fps) for i in range(5)]
    frames[2]['landmarks'][wrist][0] += .3
    qualities = assess_sequence(frames, 1000, 1000, hand)
    assert [i for i, q in enumerate(qualities) if q['excluded']] == [2]
    assert qualities[2]['issues'][0]['code'] == 'joint_jump'
    result = measure(frames, {'width': 1000, 'height': 1000, 'fps': fps},
                     {'start': 0, 'end': 4 / fps, 'anchor': 2 / fps}, hand)
    assert result['series'][2]['elbow'] is None
    assert result['series'][2]['wrist_height'] is None
    assert result['series'][3]['elbow'] is not None
    assert result['quality_summary']['jump_frames'] == 1


def test_smooth_fast_swing_is_not_an_isolated_jump():
    frames = [pose(i / 60) for i in range(5)]
    for i, f in enumerate(frames):
        f['landmarks'][16][0] = .4 + i * .09
    assert not any(q['excluded'] for q in assess_sequence(frames, 1000, 1000, 'right'))


@pytest.mark.parametrize('gap', ['missing', 'time'])
def test_no_temporal_comparison_across_tracking_gap(gap):
    frames = [pose(i / 60) for i in range(3)]
    frames[1]['landmarks'][16][0] += .3
    if gap == 'missing':
        frames[0]['landmarks'] = None
    else:
        frames[2]['t'] = .5
    q = assess_sequence(frames, 1000, 1000, 'right')[1]
    assert 'temporal' not in q['checks']
    assert not q['excluded']


def test_degenerate_and_overlong_arm_exclude_both_measurements():
    for x in [.6, 1.2]:
        frame = pose(0)
        frame['landmarks'][16][:2] = [x, .35]
        result = measured([frame])
        assert frame['quality']['excluded']
        assert result['series'][0]['wrist_height'] is None
        assert result['series'][0]['elbow'] is None


def test_missing_core_does_not_pretend_temporal_check_passed():
    frames = [pose(i / 60) for i in range(3)]
    frames[1]['landmarks'][23][3] = .1
    q = assess_sequence(frames, 1000, 1000, 'right')[1]
    assert q['checks'] == []
    assert not q['excluded']
