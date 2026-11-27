"""Experimental per-joint evidence gate, preserving every V5 coordinate.

Projection overlap is an occlusion RISK, never verified physical occlusion.
Supported means agreement under this policy, not calibrated visibility/accuracy.
Recovery is causal: no filling hidden frames or backdating confirmation.
"""
from copy import deepcopy
import itertools
import numpy as np
from scripts.elbow_candidate_policy import RULES as SPATIAL

JOINT_MAP = {11:5, 12:6, 13:7, 14:8, 15:9, 16:10}
RULES = dict(policy='joint-availability-v6-experimental',
    confidence=SPATIAL['baseline_confidence'], peak=SPATIAL['min_simcc_peak'],
    spread_torso=SPATIAL['max_transform_spread_torso'],
    agreement_torso=SPATIAL['max_anchor_disagreement_torso'],
    min_torso_px=SPATIAL['min_torso_px'],
    opposite_separation_torso=SPATIAL['min_opposite_elbow_separation_torso'],
    wrist_root_torso=SPATIAL['max_wrist_root_distance_torso'],
    overlap_margin_torso=SPATIAL['head_margin_torso'],
    max_saturation=SPATIAL['max_saturated_fraction'],
    max_gap_seconds=SPATIAL['max_source_gap_seconds'],
    recovery_frames=SPATIAL['min_support_frames'], recovery_seconds=.05,
    coordinate_changes=False, measurement_approved=False,
    overlap_semantics='Projected head/torso overlap risk; not verified occlusion',
    score_semantics='SimCC peak is not a probability; agreement does not prove visibility')


def inside_torso(point, polygon, margin):
    """Strict interior of a convex torso quadrilateral, away from its edges."""
    edges=np.roll(polygon,-1,axis=0)-polygon
    lengths=np.linalg.norm(edges,axis=1)
    if np.any(lengths<1e-6):return False
    delta=point-polygon
    signed=(edges[:,0]*delta[:,1]-edges[:,1]*delta[:,0])/lengths
    return bool(np.all(signed>margin) or np.all(signed<-margin))


def frame_evidence(frame, observations, quality, width, height):
    hard=[];p=np.asarray(frame.get('landmarks'),dtype=float)
    if p.shape!=(33,4) or not np.isfinite(p).all():hard.append('pose_missing_or_nonfinite')
    if frame.get('quality',{}).get('excluded'):hard.append('existing_quality_excluded')
    saturation=quality.get('saturated_fraction',float('nan'))
    if not np.isfinite(saturation) or not 0<=saturation<=1:raise ValueError('Invalid pixel quality')
    if saturation>RULES['max_saturation']:hard.append('overexposed')
    result={str(j):dict(reasons=list(hard),checks={},evidence_supported=False) for j in JOINT_MAP}
    if hard:return result
    body=p[:,:2]*[width,height]
    torso=float(np.linalg.norm((body[11]+body[12]-body[23]-body[24])/2))
    context=min(p[[11,12,23,24],3])>=RULES['confidence'] and torso>=RULES['min_torso_px']
    valid_observations=len(observations)==3 and all(
        np.asarray(o.get('keypoints'),dtype=float).shape==(133,2) and
        np.asarray(o.get('scores'),dtype=float).shape==(133,) for o in observations)
    face=body[:11][p[:11,3]>=RULES['confidence']]
    polygon=body[[11,12,24,23]]
    for j,k in JOINT_MAP.items():
        row=result[str(j)];reasons=row['reasons'];checks=row['checks']
        checks.update(confidence=float(p[j,3]),torso_px=torso)
        if p[j,3]<RULES['confidence']:reasons.append('low_joint_confidence')
        if np.any(body[j]<0) or np.any(body[j]>=[width,height]):reasons.append('out_of_frame')
        if not context:reasons.append('body_context_unavailable')
        if not valid_observations:reasons.append('image_evidence_unavailable');continue
        xy=np.asarray([o['keypoints'][k] for o in observations],dtype=float)
        scores=np.asarray([o['scores'][k] for o in observations],dtype=float)
        if not np.isfinite(xy).all() or not np.isfinite(scores).all():
            reasons.append('image_evidence_nonfinite');continue
        scale=max(torso,1e-6)
        peak=float(scores.min())
        spread=max(float(np.linalg.norm(xy[a]-xy[b])/scale) for a,b in itertools.combinations(range(3),2))
        agreement=float(np.linalg.norm(np.median(xy,axis=0)-body[j])/scale)
        checks.update(min_peak=peak,spread_torso=spread,baseline_agreement_torso=agreement)
        if peak<RULES['peak']:reasons.append('weak_joint_image_evidence')
        if spread>RULES['spread_torso']:reasons.append('joint_transform_disagreement')
        if agreement>RULES['agreement_torso']:reasons.append('baseline_image_disagreement')
        if np.any(xy<0) or np.any(xy>=[width,height]):reasons.append('image_joint_out_of_frame')
        if j in (13,14,15,16) and context:
            # Require neither prediction to be confidently treated as observed
            # when it projects into the interior of the head or torso.
            points=[body[j],np.median(xy,axis=0)]
            margin=RULES['overlap_margin_torso']*torso
            if len(face)>=3:
                lo,hi=face.min(axis=0)-margin,face.max(axis=0)+margin
                if any(np.all(x>=lo) and np.all(x<=hi) for x in points):reasons.append('head_overlap_risk')
            if any(inside_torso(x,polygon,margin) for x in points):reasons.append('torso_overlap_risk')
        if j in (15,16) and context:
            opposite=10 if j==15 else 9;root=91 if j==15 else 112
            opposite_xy=np.asarray([o['keypoints'][opposite] for o in observations],dtype=float)
            root_xy=np.asarray([o['keypoints'][root] for o in observations],dtype=float)
            if not np.isfinite(opposite_xy).all() or not np.isfinite(root_xy).all():reasons.append('wrist_identity_unavailable')
            else:
                separation=float(np.linalg.norm(xy-opposite_xy,axis=1).min()/scale)
                root_distance=float(np.linalg.norm(xy-root_xy,axis=1).max()/scale)
                checks.update(opposite_wrist_separation_torso=separation,wrist_root_distance_torso=root_distance)
                if separation<RULES['opposite_separation_torso']:reasons.append('wrists_identity_ambiguous')
                if root_distance>RULES['wrist_root_torso']:reasons.append('wrist_root_disagreement')
        row['evidence_supported']=not reasons
    return result


def gate_sequence(evidence,times):
    times=np.asarray(times,dtype=float)
    if len(times)!=len(evidence) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
        raise ValueError('Aligned, finite and increasing timestamps required')
    state={str(j):dict(active=False,start=None,count=0,segment=-1) for j in JOINT_MAP}
    rows=[];events=[]
    for i,(ev,t) in enumerate(zip(evidence,times)):
        gap=i>0 and t-times[i-1]>RULES['max_gap_seconds']+1e-5
        row={}
        for joint in state:
            s=state[joint];r=deepcopy(ev[joint]);supported=r['evidence_supported']
            was_active=s['active']
            if gap or not supported:
                s.update(active=False,start=None,count=0)
                if was_active:events.append(dict(index=i,joint=int(joint),event='exit',reasons=['source_time_gap'] if gap else r['reasons']))
            if supported and not s['active']:
                if s['start'] is None:s['start']=i
                s['count']+=1
                if s['count']>=RULES['recovery_frames'] and t-times[s['start']]>=RULES['recovery_seconds']-1e-5:
                    s['active']=True;s['segment']+=1
                    events.append(dict(index=i,joint=int(joint),event='available',evidence_start=s['start'],
                        confirmation_seconds=round(float(t-times[s['start']]),5),segment_id=s['segment']))
            r.update(review_available=s['active'],state='supported' if s['active'] else 'confirming' if supported else 'uncertain',
                segment_id=s['segment'] if s['active'] else None,measurement_approved=False)
            if supported and not s['active']:r['reasons'].append('recovery_unconfirmed')
            if gap:r['reasons'].append('source_time_gap')
            row[joint]=r
        rows.append(row)
    return rows,events


def annotate(frames,variants,quality,width,height):
    if len(variants)!=3 or len(quality)!=len(frames) or any(len(v)!=len(frames) for v in variants):
        raise ValueError('Exactly aligned three image variants and pixel quality required')
    evidence=[frame_evidence(f,[v[i] for v in variants],quality[i],width,height) for i,f in enumerate(frames)]
    rows,events=gate_sequence(evidence,[f['t'] for f in frames])
    out=deepcopy(frames)
    for f,row in zip(out,rows):
        for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
        f['joint_availability_v6']=row
    return out,events
