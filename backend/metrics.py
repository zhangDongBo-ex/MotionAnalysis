"""Image-plane measurements, never a technique score or 3D biomechanics claim."""
import math
import numpy as np
from .quality import assess_sequence, point

VISIBILITY = 0.6


def joint(frame, index, width, height):
    return point(frame, index, width, height)


def elbow_angle(frame, hand, width, height):
    indices = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    points = [joint(frame, i, width, height) for i in indices]
    if any(p is None for p in points):
        return None
    a, b, c = points
    u, v = a - b, c - b
    length = np.linalg.norm(u) * np.linalg.norm(v)
    if length < 1e-6:
        return None
    return round(math.degrees(math.acos(float(np.clip(np.dot(u, v) / length, -1, 1)))), 1)


def wrist_height(frame, hand, width, height):
    p = [joint(frame, i, width, height) for i in (11, 12, 23, 24, 16 if hand == 'right' else 15)]
    if any(x is None for x in p):
        return None
    shoulder, hip = (p[0] + p[1]) / 2, (p[2] + p[3]) / 2
    torso = np.linalg.norm(shoulder - hip)
    if torso < 10:
        return None
    return round(float((hip[1] - p[4][1]) / torso), 3)


def measure(frames, video, clip, hand):
    w, h = video['width'], video['height']
    qualities = assess_sequence(frames, w, h, hand)
    series = []
    for frame, quality in zip(frames, qualities):
        frame['quality'] = quality
        series.append({'t': frame['t'],
                       'elbow': None if quality['excluded'] else elbow_angle(frame, hand, w, h),
                       'wrist_height': None if quality['excluded'] else wrist_height(frame, hand, w, h)})
    nearest = min(series, key=lambda p: abs(p['t'] - clip['anchor'])) if series else None
    # Do not silently borrow a distant, better-looking frame across an occlusion.
    anchor = nearest if nearest and abs(nearest['t'] - clip['anchor']) <= 0.1 else None
    valid = sum(s['elbow'] is not None for s in series)
    coverage = valid / len(series) if series else 0
    heights = [s['wrist_height'] for s in series if s['wrist_height'] is not None]
    warnings = []
    excluded = sum(q['excluded'] for q in qualities)
    if excluded:
        warnings.append(f'{excluded} 帧骨架质量异常或关节身份不确定，已排除其肘角和腕高；骨架及修正依据保留供复核。')
    if video['fps'] < 45:
        warnings.append('视频低于 45 fps，快速挥拍细节可能缺失；建议使用 60 fps 拍摄。')
    if coverage < 0.8:
        warnings.append('排除异常后，持拍侧肩、肘、腕的有效测量不足 80%，请检查遮挡、骨架异常或人物过小。')
    if not anchor or anchor['elbow'] is None:
        warnings.append('关键时刻的持拍侧关节不可可靠测量，请检查画面或调整关键时刻。')
    return {
        'quality_summary': {'excluded_frames': excluded,
                            'shape_frames': sum(any(x['code'].startswith('shape_') for x in q['issues']) for q in qualities),
                            'jump_frames': sum(any(x['code'] == 'joint_jump' for x in q['issues']) for q in qualities),
                            'temporal_checked_frames': sum('temporal' in q['checks'] for q in qualities)},
        'coverage': round(coverage, 3),
        'anchor_elbow': anchor['elbow'] if anchor else None,
        'anchor_sample_time': anchor['t'] if anchor else None,
        'wrist_height_range': round(max(heights) - min(heights), 2) if len(heights) >= 3 and len(heights) / max(len(series), 1) >= .8 else None,
        'before_anchor': round(clip['anchor'] - clip['start'], 3),
        'after_anchor': round(clip['end'] - clip['anchor'], 3),
        'series': series, 'warnings': warnings,
    }
