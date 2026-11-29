"""Descriptive pixel comparisons, kept separate from measurement approval."""
import math
import statistics

VARIANTS = ('baseline', 'v4', 'v5')
CHANGE_TOLERANCE_PX = 0.01


def usable(frame, variant):
    points = frame.get('variants', {}).get(variant)
    return bool(points and len(points) > 14 and len(points[14]) >= 2
                and all(isinstance(v, (int, float)) and math.isfinite(v) for v in points[14][:2])
                and (variant != 'v5' or frame.get('review_valid', False)))


def build_summary(data):
    frames = {frame['index']: frame for frame in data['frames']}
    rows = []
    for ref in sorted(data['references'], key=lambda ref: ref['index']):
        frame = frames[ref['index']]
        distances = {}
        for variant in VARIANTS:
            value = ref['distance_px'].get(variant)
            distances[variant] = value if (usable(frame, variant) and isinstance(value, (int, float))
                                          and math.isfinite(value) and value >= 0) else None
        gains = {v: distances['baseline'] - distances[v]
                 if distances['baseline'] is not None and distances[v] is not None else None
                 for v in ('v4', 'v5')}
        rows.append({'index': ref['index'], 't': frame['t'], 'source_t': frame['source_t'],
                     'xy': ref['xy'], 'uncertainty_px': ref.get('uncertainty_px'),
                     'distance_px': distances, 'gain_px': gains})
    stats = {}
    for variant in VARIANTS:
        samples = [row for row in rows if row['distance_px'][variant] is not None]
        values = [row['distance_px'][variant] for row in samples]
        worst = max(samples, key=lambda row: row['distance_px'][variant]) if samples else None
        radii = [row for row in samples if row['uncertainty_px'] is not None]
        comparison = None
        if variant != 'baseline':
            paired = [row for row in rows if row['gain_px'][variant] is not None]
            comparison = {
                'paired_count': len(paired),
                'mean_gain_px': statistics.mean(row['gain_px'][variant] for row in paired) if paired else None,
                'closer_frames': [row['index'] for row in paired if row['gain_px'][variant] > CHANGE_TOLERANCE_PX],
                'further_frames': [row['index'] for row in paired if row['gain_px'][variant] < -CHANGE_TOLERANCE_PX],
                'unchanged_frames': [row['index'] for row in paired if abs(row['gain_px'][variant]) <= CHANGE_TOLERANCE_PX],
            }
        available = sum(usable(frame, variant) for frame in frames.values())
        stats[variant] = {
            'sample_count': len(samples), 'mean_px': statistics.mean(values) if values else None,
            'median_px': statistics.median(values) if values else None,
            'max_px': worst['distance_px'][variant] if worst else None,
            'max_frame': worst['index'] if worst else None,
            'available_frames': available, 'unavailable_frames': len(frames) - available,
            'uncertainty_sample_count': len(radii),
            'within_uncertainty_count': sum(row['distance_px'][variant] <= row['uncertainty_px'] for row in radii),
            'comparison': comparison,
        }
    ranges = []
    ordered = data['frames']
    for i, frame in enumerate(ordered):
        if frame.get('review_valid', True):
            continue
        reasons = frame.get('reasons', [])
        if ranges and ranges[-1]['last_position'] == i - 1:
            ranges[-1].update(last=frame['index'], last_position=i)
            ranges[-1]['reasons'] = sorted(set(ranges[-1]['reasons'] + reasons))
        else:
            ranges.append({'first': frame['index'], 'last': frame['index'], 'last_position': i,
                           'start': frame['t'], 'reasons': sorted(set(reasons))})
    for interval in ranges:
        position = interval.pop('last_position')
        interval['end'] = ordered[position + 1]['t'] if position + 1 < len(ordered) else data['video']['duration']
    annotation = data.get('annotations', {
        'kind': 'human', 'total': len(rows), 'visible': len(rows), 'confirmed': len(rows), 'reviewer': '',
    })
    return {
        'schema': 'motion-experiment-summary-v1', 'experiment_id': data.get('id', 'elbow-v5'),
        'source_sha256': data['source_sha256'], 'run_sha256': data['run_sha256'],
        'reference_revision': data.get('reference_provenance', {}).get('revision'),
        'reviewed_at': data.get('reference_provenance', {}).get('reviewed_at'),
        'annotations': annotation, 'video': data['video'], 'frame_count': len(frames),
        'reference_count': len(rows), 'change_tolerance_px': CHANGE_TOLERANCE_PX,
        'variants': stats, 'frames': rows, 'unavailable_ranges': ranges,
        'measurement_approved': False, 'production_promoted': False,
    }
