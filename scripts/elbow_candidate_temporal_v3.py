"""Offline elbow-specific evidence for isolated gaps, followed by unchanged V2.

Only single-frame holes between ORIGINAL V1 admissions may be reconsidered.
No human labels, frame IDs, source IDs, or new numerical thresholds are inputs.
This changes the admission mask; the resulting coordinates remain estimates.
"""
from copy import deepcopy
import itertools
import numpy as np
from scripts.elbow_candidate_policy import RULES as SPATIAL_RULES
from scripts.elbow_candidate_temporal_v2 import RULES as TEMPORAL_RULES, smooth_candidates

RULES = dict(policy='offline-elbow-temporal-v3',
    isolated_gap_frames=1, permitted_original_failures=['transform_disagreement'],
    required_transform_joint_ids=[5, 6, 7, 8],
    transform_threshold=SPATIAL_RULES['max_transform_spread_torso'],
    temporal_rules=TEMPORAL_RULES,
    require_both_original_v1_neighbours=True,
    retain_wrist_identity_peak_geometry_exposure_checks=True)


def bridge_candidates(baseline, v1, variants, width, height):
    if len(variants) != 3 or len(baseline) != len(v1):
        raise ValueError('Exact baseline, V1 and three observation streams required')
    times = [f['t'] for f in baseline]
    if any([f['t'] for f in v] != times for v in [v1, *variants]):
        raise ValueError('Observation alignment mismatch')
    if width <= 0 or height <= 0 or not np.isfinite(times).all() or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('Finite increasing times and positive dimensions required')
    out = deepcopy(v1)
    admitted = [bool(f.get('offline_elbow_candidate', {}).get('applied')) for f in v1]
    audit = []
    for i in range(1, len(out)-1):
        old = v1[i].get('offline_elbow_candidate', {})
        if admitted[i] or not (admitted[i-1] and admitted[i+1]):
            continue
        if old.get('failures') != RULES['permitted_original_failures']:
            continue
        if max(times[i]-times[i-1], times[i+1]-times[i]) > TEMPORAL_RULES['max_source_gap_seconds']+1e-5:
            continue
        if not baseline[i].get('landmarks') or baseline[i].get('quality', {}).get('excluded'):
            continue
        if baseline[i]['landmarks'][14][3] >= SPATIAL_RULES['baseline_confidence']:
            continue
        torso = old.get('checks', {}).get('torso_px')
        if not torso or not np.isfinite(torso) or torso < SPATIAL_RULES['min_torso_px']:
            continue
        xy = np.asarray([v[i]['keypoints'] for v in variants], dtype=float)
        if xy.shape != (3, 133, 2) or not np.isfinite(xy).all():
            raise ValueError('Three finite WholeBody observations required')
        ids = RULES['required_transform_joint_ids']
        spread = max(float(np.linalg.norm(xy[a, ids]-xy[b, ids], axis=1).max()/torso)
                     for a, b in itertools.combinations(range(3), 2))
        row = dict(index=i, accepted=False, original_failures=old['failures'],
                   original_chain_spread=old['checks']['transform_spread_torso'],
                   shoulder_elbow_spread=spread,
                   reason='shoulder_elbow_transform_disagreement')
        if spread <= RULES['transform_threshold']:
            # Never interpolate across the hole: take the registered original
            # image observation as input to the same V2 temporal estimator.
            if not np.array_equal(xy[0, 8], old['candidate_xy']):
                raise ValueError('Cached original image candidate mismatch')
            if baseline[i]['landmarks'] != v1[i]['landmarks']:
                raise ValueError('Rejected V1 frame must match baseline')
            out[i]['landmarks'][14][:2] = (xy[0, 8]/[width, height]).tolist()
            out[i]['offline_elbow_candidate'].update(applied=True,
                coordinate_source='RTMW_original_current_image_gap_reconsidered')
            # Preserve failures and eligibility from the original V1 audit.
            row.update(accepted=True, reason='isolated_wrist_hand_spread_only')
        audit.append(row)
    return out, audit


def fuse_candidates(baseline, v1, variants, width, height):
    bridged, evidence = bridge_candidates(baseline, v1, variants, width, height)
    frames, temporal = smooth_candidates(baseline, bridged, width, height)
    extra = {a['index'] for a in evidence if a['accepted']}
    for i, frame in enumerate(frames):
        entry = frame.pop('offline_elbow_temporal', None)
        if entry is not None:
            entry['original_v1_admitted'] = bool(v1[i].get('offline_elbow_candidate', {}).get('applied'))
            entry['estimator_input_admitted'] = entry.pop('v1_admitted')
            entry['new_current_image_evidence'] = i in extra
            frame['offline_elbow_temporal_v3'] = entry
    temporal.update(no_new_spatial_admissions=not bool(extra),
                    additional_image_admissions=sorted(extra), evidence=evidence,
                    temporal_policy_unchanged=True)
    return frames, temporal
