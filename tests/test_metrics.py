import pytest
from backend.metrics import elbow_angle, measure


def frame(t=0, visible=True):
    points = [[.5, .5, 0, 1] for _ in range(33)]
    # A 90-degree elbow in a non-square image; distances must use pixel coordinates.
    points[12] = [.3, .2, 0, 1]
    points[14] = [.3, .5, 0, 1]
    points[16] = [.6, .5, 0, 1 if visible else .1]
    points[11] = [.32, .2, 0, 1]
    points[23] = [.32, .7, 0, 1]
    points[24] = [.3, .7, 0, 1]
    return {'t': t, 'landmarks': points}


def test_angle_uses_image_aspect_ratio():
    f = frame()
    f['landmarks'][12][:2] = [.4, .3]
    f['landmarks'][14][:2] = [.3, .5]
    f['landmarks'][16][:2] = [.4, .7]
    assert elbow_angle(f, 'right', 200, 100) == pytest.approx(90)


def test_missing_joint_is_not_a_zero_angle():
    assert elbow_angle(frame(visible=False), 'right', 1920, 1080) is None
    assert elbow_angle({'t': 0, 'landmarks': None}, 'right', 1920, 1080) is None


def test_no_distant_frame_borrowing_for_anchor():
    result = measure([frame(0), frame(1)], {'width': 1920, 'height': 1080, 'fps': 60}, {'start': 0, 'end': 1, 'anchor': .5}, 'right')
    assert result['anchor_elbow'] is None


def test_coverage_and_missing_data_warning():
    result = measure([frame(0), frame(.1, False)], {'width': 1920, 'height': 1080, 'fps': 30}, {'start': 0, 'end': 1, 'anchor': 0}, 'right')
    assert result['coverage'] == .5
    assert len(result['warnings']) == 2
    assert result['anchor_elbow'] == 90


def test_empty_video_produces_no_fabricated_metrics():
    result = measure([], {'width': 1920, 'height': 1080, 'fps': 60}, {'start': 0, 'end': 1, 'anchor': .5}, 'left')
    assert result['coverage'] == 0
    assert result['anchor_elbow'] is None
    assert result['wrist_height_range'] is None
