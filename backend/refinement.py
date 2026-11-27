"""Experimental offline 2D elbow refinement. Never changes shoulder/wrist points.

Rules are exploratory, not calibrated biomechanics. No annotation coordinates or
hard-coded video times enter inference. Keep this opt-in in QA until wider validation.
"""
from copy import deepcopy
import numpy as np
from .quality import point

RULES = {'min_speed_torso_per_second': 2., 'min_alignment': .8,
         'min_disagreement_torso': .05, 'max_disagreement_torso': .35,
         'min_length_ratio': .65, 'max_length_ratio': 1.35, 'max_neighbor_seconds': .1,
         'transition_seconds': 1/30}

BURST_RULES = {**RULES, 'policy': 'burst-v2',
               'min_burst_speed_torso_per_second': 6.,
               'min_burst_support_seconds': 1/30,
               'transition_seconds': 1/20,
               'max_correction_step_fraction': .5}


def _refine_bursts(result, forward, backward, elbow, width, height):
    """Keep supported bursts; bound correction slew including both zero endpoints.

    A common run scale preserves correction directions and relative weights. The
    norm bound guarantees each output step differs from the input by at most 50%
    of its length (thus no new stop or reversal). It does NOT prove localization.
    """
    i = 0
    while i < len(result):
        if not result[i]['refinement']['applied']:
            i += 1
            continue
        start = i
        while i+1 < len(result) and result[i+1]['refinement']['applied']:
            i += 1
        end = i
        support_start = None
        support_seconds = 0.
        for j in range(start, end+1):
            if result[j]['refinement']['speed'] >= BURST_RULES['min_burst_speed_torso_per_second']:
                if support_start is None:
                    support_start = forward[j]['t']
                support_seconds = max(support_seconds, forward[j]['t']-support_start)
            else:
                support_start = None
        supported = support_seconds + 1e-5 >= BURST_RULES['min_burst_support_seconds']
        weights = np.zeros(end-start+3)
        correction = np.zeros((len(weights), 2))
        for j in range(start, end+1):
            t = forward[j]['t']
            u = min(1., (t-forward[start-1]['t'])/BURST_RULES['transition_seconds'],
                    (forward[end+1]['t']-t)/BURST_RULES['transition_seconds'])
            weight = u*u*(3-2*u) if supported else 0.
            k = j-start+1
            weights[k] = weight
            p, q = forward[j]['landmarks'][elbow], backward[j]['landmarks'][elbow]
            correction[k] = weight*(np.array(q[:2])-p[:2])*[width, height]
        scale = 1.
        for k in range(1, len(weights)):
            j = start-1+k
            p, q = [forward[n]['landmarks'][elbow] for n in (j-1, j)]
            observed_step = np.linalg.norm((np.array(q[:2])-p[:2])*[width, height])
            correction_step = np.linalg.norm(correction[k]-correction[k-1])
            if correction_step > 1e-12:
                scale = min(scale, BURST_RULES['max_correction_step_fraction']*observed_step/correction_step)
        for j in range(start, end+1):
            out = result[j]
            out['landmarks'][elbow] = deepcopy(forward[j]['landmarks'][elbow])
            weight = weights[j-start+1]*scale
            audit = out['refinement']
            audit.update(policy='burst-v2', applied=bool(weight > 0), weight=float(weight),
                         burst_support_seconds=round(support_seconds, 5), slew_scale=float(scale),
                         reason='supported_burst_elbow_xy' if weight > 0 else
                         'insufficient_burst_support' if not supported else 'stationary_boundary')
            if weight > 0:
                p, q = forward[j]['landmarks'][elbow], backward[j]['landmarks'][elbow]
                # Retain full precision so rounding cannot violate the slew bound.
                out['landmarks'][elbow][:2] = [p[k]+weight*(q[k]-p[k]) for k in (0, 1)]
                out['landmarks'][elbow][3] = min(p[3], q[3])
        i += 1
    return result


def refine_elbows(forward, backward, width, height, hand, gated=True, *, policy='legacy-v1'):
    if policy not in ('legacy-v1', 'burst-v2') or (policy == 'burst-v2' and not gated):
        raise ValueError('Unknown or incompatible refinement policy')
    if hand not in ('left', 'right'):
        raise ValueError('Unknown hand')
    if len(forward) != len(backward) or any(a['t'] != b['t'] for a, b in zip(forward, backward)):
        raise ValueError('Exact forward/backward sample alignment required')
    if any(b['t'] <= a['t'] for a, b in zip(forward, forward[1:])):
        raise ValueError('Strictly increasing source timestamps required')
    shoulder, elbow, wrist = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    result = []
    for i, (f, back) in enumerate(zip(forward, backward)):
        out = {'t': f['t'], 'landmarks': deepcopy(f['landmarks'])}
        audit = {'applied': False, 'joint': elbow, 'reason': 'unavailable'}
        out['refinement'] = audit
        result.append(out)
        if f.get('quality', {}).get('excluded') or back.get('quality', {}).get('excluded'):
            audit['reason'] = 'quality_rejected'
            continue
        s, e, w, candidate = [point(frame, joint, width, height) for frame, joint in
                              [(f, shoulder), (f, elbow), (f, wrist), (back, elbow)]]
        if any(p is None for p in (s, e, w, candidate)):
            continue
        if gated:
            if i == 0 or i == len(forward)-1:
                audit['reason'] = 'endpoint'
                continue
            prev, nxt = forward[i-1], forward[i+1]
            if any(x.get('quality', {}).get('excluded') for x in (prev, nxt)):
                audit['reason'] = 'neighbor_rejected'
                continue
            dt0, dt1 = f['t']-prev['t'], nxt['t']-f['t']
            if max(dt0, dt1) > RULES['max_neighbor_seconds']:
                audit['reason'] = 'time_gap'
                continue
            core = [point(f, j, width, height) for j in (11, 12, 23, 24)]
            neighbours = [[point(row, j, width, height) for j in (elbow, 23, 24)] for row in (prev, nxt)]
            if any(p is None for p in core) or any(p is None for row in neighbours for p in row):
                continue
            torso = float(np.linalg.norm((core[0]+core[1]-core[2]-core[3])/2))
            if torso < 10:
                audit['reason'] = 'small_torso'
                continue
            relative = [row[0]-(row[1]+row[2])/2 for row in neighbours]
            velocity = (relative[1]-relative[0])/((dt0+dt1)*torso)
            delta = (candidate-e)/torso
            speed, disagreement = float(np.linalg.norm(velocity)), float(np.linalg.norm(delta))
            alignment = float(np.dot(velocity, delta)/(speed*disagreement)) if speed*disagreement > 1e-9 else 0.
            audit.update(speed=round(speed, 4), disagreement=round(disagreement, 4), alignment=round(alignment, 4))
            if (speed < RULES['min_speed_torso_per_second'] or alignment < RULES['min_alignment']
                    or not RULES['min_disagreement_torso'] <= disagreement <= RULES['max_disagreement_torso']):
                audit['reason'] = 'no_consistent_forward_correction'
                continue
            old_lengths = [np.linalg.norm(e-s), np.linalg.norm(e-w)]
            new_lengths = [np.linalg.norm(candidate-s), np.linalg.norm(candidate-w)]
            if (any(length < 2 for length in old_lengths)
                    or any(length < 2 or length > 1.8*torso for length in new_lengths)
                    or any(not RULES['min_length_ratio'] <= new/old <= RULES['max_length_ratio']
                           for new, old in zip(new_lengths, old_lengths))):
                audit['reason'] = 'segment_change_rejected'
                continue
        # Preserve forward Z; only 2D localization is being tested.
        out['landmarks'][elbow][:2] = back['landmarks'][elbow][:2]
        out['landmarks'][elbow][3] = min(f['landmarks'][elbow][3], back['landmarks'][elbow][3])
        audit.update(applied=True, reason='backward_elbow_xy', weight=1.)
    if policy == 'burst-v2':
        return _refine_bursts(result, forward, backward, elbow, width, height)
    if gated:
        # Ramp the correction, not the observed arm trajectory. Do not leak the
        # correction into rejected frames. At 60fps run edges receive half weight.
        i = 0
        while i < len(result):
            if not result[i]['refinement']['applied']:
                i += 1
                continue
            start = i
            while i+1 < len(result) and result[i+1]['refinement']['applied']:
                i += 1
            end = i
            for j in range(start, end+1):
                t = forward[j]['t']
                left = t-forward[start-1]['t']
                right = forward[end+1]['t']-t
                weight = min(1., left/RULES['transition_seconds'], right/RULES['transition_seconds'])
                p, q = forward[j]['landmarks'][elbow], backward[j]['landmarks'][elbow]
                result[j]['landmarks'][elbow][:2] = [round(p[k]+weight*(q[k]-p[k]),5) for k in (0,1)]
                result[j]['refinement']['weight'] = round(weight,4)
            i += 1
    return result
