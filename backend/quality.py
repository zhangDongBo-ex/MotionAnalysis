"""Conservative 2D observation checks, not anatomical or technique judgements.

Offline, symmetric checks intentionally use future frames. No interpolation or repair
is written back to landmarks. Thresholds are versioned with the measurement pipeline.
"""
import numpy as np

VISIBILITY = .6


def point(frame, index, width, height):
    points = frame.get('landmarks')
    if not points or len(points) <= index:
        return None
    p = points[index]
    if len(p) < 4 or not np.isfinite([p[0], p[1], p[3]]).all() or p[3] < VISIBILITY:
        return None
    return np.array([p[0] * width, p[1] * height])


def assess_sequence(frames, width, height, hand):
    """Return one auditable quality record per input frame, retaining original data."""
    arm = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    indices = sorted(set((11, 12, 23, 24) + arm))
    rows = []
    for frame in frames:
        p = {i: point(frame, i, width, height) for i in indices}
        core = all(p[i] is not None for i in (11, 12, 23, 24))
        hip = (p[23] + p[24]) / 2 if core else None
        torso = float(np.linalg.norm((p[11] + p[12]) / 2 - hip)) if core else None
        rows.append({'p': p, 'hip': hip, 'torso': torso})
    output = [{'excluded': False, 'issues': [], 'checks': []} for _ in frames]

    def flag(i, code, detail):
        output[i]['excluded'] = True
        output[i]['issues'].append({'code': code, 'detail': detail})

    for i,frame in enumerate(frames):
        observation=frame.get('wrist_observation',{})
        if observation.get('applied') and not observation.get('measurement_approved',False):
            output[i]['checks'].append('wrist_observation')
            flag(i,'wrist_observation_unvalidated','独立模型腕点观测尚未经校准验证，暂不参与肘角和腕高统计。')
        bridge=frame.get('wrist_bridge',{})
        if bridge.get('identity_uncertain') and bridge.get('joint')==arm[2]:
            output[i]['checks'].append('wrist_identity')
            flag(i,'wrist_identity_uncertain','腕点身份尚不确定；时序估计仅供复核，不参与肘角和腕高统计。')

    for i, row in enumerate(rows):
        torso, p = row['torso'], row['p']
        if torso is None:
            continue
        output[i]['checks'].append('shape')
        if torso < 10:
            flag(i, 'shape_torso', '躯干尺度过小或塌缩，归一化测量不可靠。')
            continue
        # Do not reject short projected arms: genuine foreshortening is common.
        lengths = [float(np.linalg.norm(p[a] - p[b])) for a, b in zip(arm, arm[1:])
                   if p[a] is not None and p[b] is not None]
        if any(length < 2 or length > 1.8 * torso for length in lengths):
            flag(i, 'shape_arm', '持拍臂投影长度退化或相对躯干过长。')

    # A local median can reject a collapsed first detection without a previous pose.
    # At least three independent, usable neighbours; do not span long tracking gaps.
    for i, row in enumerate(rows):
        if row['torso'] is None or output[i]['excluded']:
            continue
        neighbours = [r['torso'] for j, r in enumerate(rows)
                      if i != j and abs(frames[j]['t'] - frames[i]['t']) <= .25
                      and r['torso'] is not None and r['torso'] >= 10
                      and not any(x['code'] == 'shape_arm' for x in output[j]['issues'])]
        if len(neighbours) >= 3:
            output[i]['checks'].append('local_scale')
            ratio = row['torso'] / float(np.median(neighbours))
            if ratio < .5 or ratio > 2:
                flag(i, 'shape_scale', '躯干长度相对邻近帧突变超过两倍，疑似骨架形态异常。')

    # Two-sided spikes only. Never compare across a missing/shape-rejected frame;
    # one rejected spike therefore cannot poison the following valid observation.
    for i in range(1, len(frames) - 1):
        triple = (i - 1, i, i + 1)
        if any(rows[j]['torso'] is None or output[j]['excluded'] for j in triple):
            continue
        dt0, dt1 = frames[i]['t'] - frames[i - 1]['t'], frames[i + 1]['t'] - frames[i]['t']
        if not (0 < dt0 <= .1 and 0 < dt1 <= .1):
            continue
        scale = float(np.median([rows[j]['torso'] for j in triple]))
        output[i]['checks'].append('temporal')
        bad = []
        for index in indices:
            positions = [rows[j]['p'][index] for j in triple]
            if any(p is None for p in positions):
                continue
            # Pixel displacement / torso / actual seconds; translation of the whole
            # body is allowed at a generous threshold. Wrist gets the widest margin.
            a, b, c = [p / scale for p in positions]
            speed = 30 if index == arm[2] else 20 if index == arm[1] else 10
            predicted = a + (c - a) * dt0 / (dt0 + dt1)
            if (np.linalg.norm(b - a) > .12 + speed * dt0
                    and np.linalg.norm(b - c) > .12 + speed * dt1
                    and np.linalg.norm(c - a) <= .12 + speed * (dt0 + dt1)
                    and np.linalg.norm(b - predicted) > .35):
                bad.append(str(index))
        if bad:
            flag(i, 'joint_jump', f'关节 {"、".join(bad)} 相对前后帧出现孤立突跳。')
    return output
