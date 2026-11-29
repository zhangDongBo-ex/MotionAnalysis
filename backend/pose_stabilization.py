"""Offline experimental stabilization; never fills missing arm observations."""
from copy import deepcopy
import math
import statistics


def stabilize_slow_arm(frames, width, height, hand='right'):
    """Median of three observations only when the entire arm moves slowly.

    Input frames are already measured/quality-checked. Missing source angles stay
    ineligible, endpoints are unchanged, and confidence/z values are never edited.
    Uses a future frame, so this is an offline research candidate, not real time.
    """
    if hand not in ('right', 'left'):
        raise ValueError('Unsupported hand')
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    result = deepcopy(frames)

    def usable(frame):
        points = frame.get('landmarks')
        if frame.get('angle') is None or frame.get('quality', {}).get('excluded') or not points:
            return False
        for index in set(arm + (11, 12, 23, 24)):
            if len(points) <= index or len(points[index]) < 4:
                return False
            p = points[index]
            if not all(math.isfinite(p[k]) for k in (0, 1, 3)) or p[3] < .6 or not (0 <= p[0] < 1 and 0 <= p[1] < 1):
                return False
        return True

    def xy(frame, index):
        p = frame['landmarks'][index]
        return (p[0]*width, p[1]*height)

    def torso(frame):
        s = [xy(frame, i) for i in (11, 12)]
        h = [xy(frame, i) for i in (23, 24)]
        return math.dist([(s[0][k]+s[1][k])/2 for k in (0, 1)],
                         [(h[0][k]+h[1][k])/2 for k in (0, 1)])

    for i, target in enumerate(result):
        info = {'applied': False, 'reason': 'endpoint', 'source_angle_valid': frames[i].get('angle') is not None}
        target['stabilization'] = info
        if i == 0 or i == len(frames)-1:
            continue
        triple = frames[i-1:i+2]
        if not all(usable(f) for f in triple):
            info['reason'] = 'missing_or_rejected_neighbor'
            continue
        if not all(0 < triple[k+1]['t']-triple[k]['t'] <= .1 for k in (0, 1)):
            info['reason'] = 'time_gap'
            continue
        scale = statistics.median(torso(f) for f in triple)
        spread = max(math.dist(xy(triple[a], j), xy(triple[b], j))
                     for j in arm for a, b in ((0, 1), (1, 2), (0, 2)))
        if scale < 10 or spread > .05*scale:
            info['reason'] = 'motion_gate'
            continue
        for j in arm:
            for k in (0, 1):
                target['landmarks'][j][k] = statistics.median(f['landmarks'][j][k] for f in triple)
        info.update(applied=True, reason='slow_arm_median3', frame_indices=[i-1, i, i+1],
                    spread_px=spread, torso_px=scale)
    return result
