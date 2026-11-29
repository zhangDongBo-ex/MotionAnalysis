"""Offline experimental vetoes for ambiguous v4 reversal corrections.

Keep v3's accepted windows. A v4 fallback must affect a single joint, have
five usable source observations, and not oppose the four neighbors' median
direction. A zero neighbor correction is neutral, not confirmation.
This conservative heuristic does not establish anatomical ground truth.
"""
from copy import deepcopy
import math
import statistics

from .pose_stabilization_v4 import stabilize_quiet_reversals


def _usable_context(frame, arm, width, height):
    points = frame.get('landmarks')
    if (frame.get('angle') is None or not math.isfinite(frame['angle'])
            or frame.get('quality', {}).get('excluded') or not points):
        return False
    for j in set(arm + (11, 12, 23, 24)):
        if len(points) <= j or len(points[j]) < 4:
            return False
        p = points[j]
        if (not all(math.isfinite(p[k]) for k in (0, 1, 3)) or p[3] < .6
                or not (0 <= p[0] < 1 and 0 <= p[1] < 1)):
            return False
    center = lambda a, b: [(points[a][k]+points[b][k])/2*scale
                           for k, scale in enumerate((width, height))]
    return math.dist(center(11, 12), center(23, 24)) >= 10


def stabilize_supported_reversals(frames, width, height, hand='right'):
    """Transform xy only; callers remeasure and preserve source invalid angles.

    Uses two future source frames. No annotations, dataset names or frame IDs
    enter the decision; frame positions only determine available neighbors.
    """
    result = stabilize_quiet_reversals(frames, width, height, hand)
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    for i, row in enumerate(result):
        info = row['stabilization']
        info['candidate_version'] = 5
        if info['reason'] != 'quiet_reversal_beside_steady_motion':
            continue
        proposed = info['reversal_check']['applied_joints'][:]
        support = {'proposed_joints': proposed, 'window': 5,
                   'direction_dot_px2': None, 'accepted': False}
        info['support_check'] = support
        reason = None
        if len(proposed) != 1:
            reason = 'ambiguous_multi_joint_reversal'
        elif i < 2 or i+2 >= len(frames):
            reason = 'incomplete_five_frame_context'
        else:
            context = frames[i-2:i+3]
            if not all(_usable_context(f, arm, width, height) for f in context):
                reason = 'unusable_five_frame_context'
            elif not all(0 < b['t']-a['t'] <= .1 for a, b in zip(context, context[1:])):
                reason = 'five_frame_time_gap'
            else:
                j = proposed[0]
                delta3 = [(row['landmarks'][j][k]-frames[i]['landmarks'][j][k])*scale
                          for k, scale in enumerate((width, height))]
                neighbors = context[:2] + context[3:]
                delta_neighbors = [(statistics.median(f['landmarks'][j][k] for f in neighbors)
                           - frames[i]['landmarks'][j][k])*scale
                          for k, scale in enumerate((width, height))]
                dot = sum(a*b for a, b in zip(delta3, delta_neighbors))
                support.update(frame_indices=list(range(i-2, i+3)),
                               correction3_px=delta3, neighbor_median_correction_px=delta_neighbors,
                               direction_dot_px2=dot)
                if dot < 0:
                    reason = 'opposed_by_neighbor_median'
        if reason:
            # v4's fallback starts from the unfiltered source, after v3 rejects it.
            restored = deepcopy(frames[i])
            info.update(applied=False, reason=reason)
            info['reversal_check']['applied_joints'] = []
            restored['stabilization'] = info
            result[i] = restored
        else:
            support['accepted'] = True
    return result
