"""More conservative offline motion gate for the frozen median3 candidate."""
from copy import deepcopy
from .pose_stabilization import stabilize_slow_arm


def stabilize_quiet_arm(frames, width, height, hand='right'):
    """Keep v2's missing-data guards; restrict stabilization to 3% torso spread.

    This is an experimental landmark transform. Callers must recompute pixel
    joints, quality and measurements, preserving the original invalid-angle mask.
    References, dataset IDs and frame numbers are not inputs to this decision.
    """
    result = stabilize_slow_arm(frames, width, height, hand)
    for i, row in enumerate(result):
        info = row['stabilization']
        info['max_spread_in_torso_lengths'] = .03
        if info['applied'] and info['spread_px'] > .03 * info['torso_px']:
            restored = deepcopy(frames[i])
            restored['stabilization'] = {**info, 'applied': False, 'reason': 'quieter_motion_gate'}
            result[i] = restored
    return result
