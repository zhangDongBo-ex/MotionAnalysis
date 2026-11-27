"""Experimental current-image wrist observations; no coordinate interpolation."""
from copy import deepcopy
import numpy as np
from .quality import point

OBSERVATION_RULES={'policy':'rtmw-wrist-observation-v3','min_simcc_peak':2.5,
    'min_wrist_separation_torso':.08,'max_wrist_root_distance_torso':.06,
    'max_transform_spread_torso':.10,'max_body_disagreement_torso':.25,
    'max_wrist_change_torso':.5,'max_forearm_torso':1.2,'max_source_gap_seconds':.025}


def observation_evidence(frame,observations,width,height):
    """Audit ALL variants, including rejected frames. Raw SimCC peaks are not probabilities."""
    body={j:point(frame,j,width,height) for j in (11,12,23,24,13,14,15,16)}
    required=(11,12,23,24,15,16)
    if (frame.get('quality',{}).get('excluded') or any(body[j] is None for j in required)
            or all(body[j] is None for j in (13,14))):
        return {'accepted':False,'reason':'baseline_unavailable'}
    torso=float(np.linalg.norm((body[11]+body[12]-body[23]-body[24])/2))
    if torso<10:return {'accepted':False,'reason':'small_torso'}
    if len(observations)!=3:raise ValueError('Original, padded and mirrored observations required')
    wrists=[];roots=[];peaks=[];body_errors=[]
    for row in observations:
        if row.get('keypoints') is None or row.get('scores') is None:
            return {'accepted':False,'reason':'observation_missing'}
        xy=np.asarray(row['keypoints'],dtype=float);score=np.asarray(row['scores'],dtype=float)
        if xy.shape!=(133,2) or score.shape!=(133,):raise ValueError('COCO WholeBody 133 required')
        ids=[5,6,7,8,9,10,91,112]
        if not np.isfinite(xy[ids]).all() or not np.isfinite(score[ids]).all():
            return {'accepted':False,'reason':'nonfinite_observation'}
        wrists.append(xy[[9,10]]);roots.append(xy[[91,112]]);peaks.extend(score[ids].tolist())
        body_errors.extend([float(np.linalg.norm(xy[a]-body[b])/torso) for a,b in [(5,11),(6,12),(7,13),(8,14)] if body[b] is not None])
    wrists=np.array(wrists);roots=np.array(roots)
    separation=min(float(np.linalg.norm(w[0]-w[1])/torso) for w in wrists)
    root_distance=float(np.max(np.linalg.norm(wrists-roots,axis=2))/torso)
    spread=max(float(np.linalg.norm(wrists[i]-wrists[j],axis=1).max()/torso) for i in range(3) for j in range(i))
    change=max(float(np.linalg.norm(wrists[0,k]-body[j])/torso) for k,j in enumerate((15,16)))
    # An unreliable legacy elbow cannot validate identity; retain it unchanged,
    # and use the new model's same-frame elbow only for a loose geometry check.
    forearm=max(float(np.linalg.norm(wrists[0,k]-(body[j] if body[j] is not None else
                np.asarray(observations[0]['keypoints'][7+k])))/torso) for k,j in enumerate((13,14)))
    checks={'min_simcc_peak':min(peaks),'min_separation_torso':separation,'max_root_distance_torso':root_distance,
        'max_transform_spread_torso':spread,'max_body_disagreement_torso':max(body_errors),
        'max_wrist_change_torso':change,'max_forearm_torso':forearm,
        'baseline_body_anchors':[j for j in (11,12,13,14) if body[j] is not None]}
    failures=[]
    if min(peaks)<OBSERVATION_RULES['min_simcc_peak']:failures.append('low_model_peak')
    if separation<OBSERVATION_RULES['min_wrist_separation_torso']:failures.append('collapsed_wrists')
    if root_distance>OBSERVATION_RULES['max_wrist_root_distance_torso']:failures.append('wrist_root_disagreement')
    if spread>OBSERVATION_RULES['max_transform_spread_torso']:failures.append('transform_disagreement')
    if max(body_errors)>OBSERVATION_RULES['max_body_disagreement_torso']:failures.append('body_identity_disagreement')
    if change>OBSERVATION_RULES['max_wrist_change_torso']:failures.append('excessive_correction')
    if forearm>OBSERVATION_RULES['max_forearm_torso']:failures.append('forearm_geometry')
    return {'accepted':not failures,'reason':'consistent_current_image' if not failures else 'rejected',
            'failures':failures,**checks}


def refine_observed_wrists(frames,variants,width,height):
    if width<=0 or height<=0:raise ValueError('Positive dimensions required')
    if len(variants)!=3:raise ValueError('Three image variants required')
    times=[f['t'] for f in frames]
    if any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Increasing source timestamps required')
    if any([r['t'] for r in rows]!=times for rows in variants):raise ValueError('Exact image/source alignment required')
    output=deepcopy(frames)
    for i,(source,result) in enumerate(zip(frames,output)):
        evidence=observation_evidence(source,[rows[i] for rows in variants],width,height)
        triggered=(i>0 and source.get('wrist_refinement',{}).get('reason')=='hands_too_close'
            and frames[i-1].get('wrist_refinement',{}).get('applied')
            and 0<source['t']-frames[i-1]['t']<=OBSERVATION_RULES['max_source_gap_seconds'])
        audit={'applied':False,'policy':OBSERVATION_RULES['policy'],'triggered':bool(triggered),'evidence':evidence}
        result['wrist_observation']=audit
        if not triggered or not evidence['accepted']:continue
        original=variants[0][i]
        confidence=min(source['landmarks'][j][3] for j in (15,16))
        audit.update(applied=True,coordinate_source='original_current_image',measurement_approved=False,
            original_landmarks={str(j):deepcopy(source['landmarks'][j]) for j in (15,16)},
            raw_simcc_peaks={str(j):original['scores'][k] for j,k in [(15,9),(16,10)]},
            visibility_source='minimum baseline pair visibility; NOT the new model confidence',
            notice='Same-frame image observation, not interpolation; Z unchanged, uncalibrated for automatic measurement.')
        for j,k in ((15,9),(16,10)):
            result['landmarks'][j][:2]=(np.array(original['keypoints'][k])/[width,height]).tolist()
            result['landmarks'][j][3]=confidence
    return output
