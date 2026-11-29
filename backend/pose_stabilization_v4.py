"""Experimental offline correction of quiet reversals beside steady motion.

Preserves v3's accepted windows. For windows rejected only by its 3% gate,
retain the inherited 5% outer limit and permit small, strongly reversing
joint trajectories only when the faster joints are coordinate-monotonic.
This is a heuristic for observed jitter, not proof of anatomical accuracy.
"""
import math
import statistics

from .pose_stabilization_v3 import stabilize_quiet_arm


def stabilize_quiet_reversals(frames, width, height, hand='right'):
    """Transform landmarks; callers must remeasure and preserve missing angles.

    Uses the next frame. Decisions depend only on frozen model observations,
    never reference annotations, dataset identity, or selected frame numbers.
    """
    result = stabilize_quiet_arm(frames, width, height, hand)
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    for i, row in enumerate(result):
        info = row['stabilization']
        info['candidate_version'] = 4
        if info['reason'] != 'quieter_motion_gate':
            continue
        # This reason implies all v2 confidence, time, shape and 5% guards passed.
        limit = .03 * info['torso_px']
        features = {}
        for j in arm:
            points = [(f['landmarks'][j][0] * width,
                       f['landmarks'][j][1] * height) for f in frames[i-1:i+2]]
            before = [points[1][k] - points[0][k] for k in (0, 1)]
            after = [points[2][k] - points[1][k] for k in (0, 1)]
            norm = math.hypot(*before) * math.hypot(*after)
            cosine = sum(a*b for a, b in zip(before, after)) / norm if norm else None
            features[j] = {
                'spread_px': max(math.dist(points[a], points[b])
                                 for a, b in ((0, 1), (1, 2), (0, 2))),
                'direction_cosine': cosine,
                'coordinate_monotonic': all(a*b >= 0 for a, b in zip(before, after)),
            }
        fast = [j for j in arm if features[j]['spread_px'] > limit]
        info['reversal_check'] = {
            'joints': features, 'fast_joints': fast,
            'max_direction_cosine': -.5, 'applied_joints': [],
        }
        if any(not features[j]['coordinate_monotonic'] for j in fast):
            info['reason'] = 'fast_joint_turn_or_jitter'
            continue
        for j in arm:
            f = features[j]
            if (f['spread_px'] > limit or f['direction_cosine'] is None
                    or f['direction_cosine'] > -.5):
                continue
            for k in (0, 1):
                row['landmarks'][j][k] = statistics.median(
                    frame['landmarks'][j][k] for frame in frames[i-1:i+2])
            info['reversal_check']['applied_joints'].append(j)
        if info['reversal_check']['applied_joints']:
            info.update(applied=True, reason='quiet_reversal_beside_steady_motion')
        else:
            info['reason'] = 'no_quiet_strong_reversal'
    return result
