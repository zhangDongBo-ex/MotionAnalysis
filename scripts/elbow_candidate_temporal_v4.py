"""Offline bounded outer extension using image evidence, with V3 step ceiling.

No labels, frame indices or source identifiers are used as policy inputs.
The .1s extension horizon is the existing fade duration. Every extra frame
requires its own image observation; propagation stops at any other failure.
"""
from copy import deepcopy
import itertools
import numpy as np
from scripts.elbow_candidate_policy import RULES as SPATIAL
from scripts.elbow_candidate_temporal_v2 import RULES as TEMPORAL, smooth_candidates, reversal_indices
from scripts.elbow_candidate_temporal_v3 import bridge_candidates, fuse_candidates as fuse_v3

RULES=dict(policy='offline-elbow-temporal-v4', extension_seconds=TEMPORAL['fade_seconds'],
    minimum_original_support_frames=SPATIAL['min_support_frames'],
    transform_ids=[5,6,7,8],transform_threshold=SPATIAL['max_transform_spread_torso'],
    exposure_exception='Normal current frame with stable inside neighbour; outside neighbour overexposed',
    max_added_step='No larger than V3 for the same clip',
    temporal_constraints=TEMPORAL,blend_backtrack_steps=12)


def extend_candidates(base,v1,variants,quality,width,height):
    seeded,inner_audit=bridge_candidates(base,v1,variants,width,height)
    if len(quality)!=len(base):raise ValueError('Exact image quality alignment required')
    for q in quality:
        if any(not np.isfinite(q[k]) for k in ['mean_luminance','saturated_fraction']):
            raise ValueError('Finite pixel quality required')
    out=deepcopy(seeded);n=len(base);times=np.array([f['t'] for f in base])
    original=np.array([bool(f.get('offline_elbow_candidate',{}).get('applied')) for f in seeded])
    runs=[];i=0
    while i<n:
        if not original[i]:i+=1;continue
        start=i
        while i+1<n and original[i+1]:i+=1
        if i-start+1>=RULES['minimum_original_support_frames']:runs.append((start,i))
        i+=1
    evidence=[]
    for start,end in runs:
        for anchor,direction in [(start,-1),(end,1)]:
            i=anchor+direction
            while 0<i<n-1 and not original[i] and abs(times[i]-times[anchor])<=RULES['extension_seconds']+1e-5:
                inside=i-direction;outside=i+direction
                audit=v1[i].get('offline_elbow_candidate',{});failures=audit.get('failures',[])
                row=dict(index=i,anchor=int(anchor),direction=direction,original_failures=failures,accepted=False)
                evidence.append(row)
                def reject(reason):row['reason']=reason
                if (not base[i].get('landmarks') or base[i].get('quality',{}).get('excluded')
                    or base[i]['landmarks'][14][3]>=SPATIAL['baseline_confidence']):
                    reject('baseline_not_eligible');break
                if max(abs(times[i]-times[inside]),abs(times[outside]-times[i]))>TEMPORAL['max_source_gap_seconds']+1e-5:
                    reject('time_gap');break
                torso=audit.get('checks',{}).get('torso_px',0)
                if not np.isfinite(torso) or torso<SPATIAL['min_torso_px']:
                    reject('missing_spatial_context');break
                xy=np.asarray([v[i]['keypoints'] for v in variants],dtype=float)
                if xy.shape!=(3,133,2) or not np.isfinite(xy).all():raise ValueError('Finite image observations required')
                ids=RULES['transform_ids']
                spread=max(float(np.linalg.norm(xy[a,ids]-xy[b,ids],axis=1).max()/torso) for a,b in itertools.combinations(range(3),2))
                row['shoulder_elbow_spread']=spread
                if failures==['transform_disagreement'] and spread<=RULES['transform_threshold']:
                    row['reason']='wrist_hand_transform_only'
                elif failures==['illumination_jump']:
                    current=quality[i];inside_q=quality[inside];outside_q=quality[outside]
                    stable=abs(current['mean_luminance']-inside_q['mean_luminance'])<=SPATIAL['max_luminance_step']
                    normal=max(current['saturated_fraction'],inside_q['saturated_fraction'])<=SPATIAL['max_saturated_fraction']
                    flash=outside_q['saturated_fraction']>SPATIAL['max_saturated_fraction']
                    row.update(inside_luminance_step=abs(current['mean_luminance']-inside_q['mean_luminance']),
                               current_saturation=current['saturated_fraction'],outside_saturation=outside_q['saturated_fraction'])
                    if not (stable and normal and flash):reject('not_an_outside_flash_only_rejection');break
                    row['reason']='normal_frame_adjacent_to_outside_flash'
                else:reject('other_failure_or_shoulder_elbow_disagreement');break
                if not np.array_equal(xy[0,8],audit['candidate_xy']):raise ValueError('Cached image candidate mismatch')
                if base[i]['landmarks']!=v1[i]['landmarks']:raise ValueError('Rejected input differs from baseline')
                out[i]['landmarks'][14][:2]=(xy[0,8]/[width,height]).tolist()
                out[i]['offline_elbow_candidate']['applied']=True
                row['accepted']=True
                i+=direction
    return out,dict(inner_evidence=inner_audit,outer_evidence=evidence,
                    outer_image_admissions=sorted({r['index'] for r in evidence if r['accepted']}))


def spatial_ok(base,inputs,xy,width,height):
    for i,f in enumerate(base):
        if not f.get('landmarks'):continue
        old=np.array(f['landmarks'][14][:2])*[width,height]
        if np.linalg.norm(xy[i]-old)<=1e-8:continue
        checks=inputs[i]['offline_elbow_candidate']['checks'];box=np.asarray(checks['head_exclusion_box']);torso=checks['torso_px']
        if np.any(xy[i]<0) or np.any(xy[i]>=[width,height]):return False
        if np.all(xy[i]>=box[:2]) and np.all(xy[i]<=box[2:]):return False
        opposite=f['landmarks'][13]
        if opposite[3]>=.6 and np.linalg.norm(xy[i]-np.array(opposite[:2])*[width,height])<SPATIAL['min_opposite_elbow_separation_torso']*torso:return False
        if np.linalg.norm(xy[i]-old)>SPATIAL['max_elbow_correction_torso']*torso:return False
    return True


def constrained_blend(base_xy,old_xy,proposal_xy,valid,budgets,spatial_check):
    """Blend toward proposal only while respecting V3's maximum added step.

    This ceiling bounds added distance versus baseline, not acceleration or
    arbitrary perceived jitter. Reversal and original correction bounds remain.
    """
    edges=valid[:-1]&valid[1:]
    bstep=np.linalg.norm(np.diff(base_xy,axis=0),axis=1)
    oldstep=np.linalg.norm(np.diff(old_xy,axis=0),axis=1)
    ceiling=max(0.,float(np.max((oldstep-bstep)[edges],initial=0.)))
    trials=[];chosen=old_xy.copy();alpha=0.
    for k in range(RULES['blend_backtrack_steps']):
        weight=2.**-k;candidate=old_xy+weight*(proposal_xy-old_xy)
        corr=candidate-base_xy
        added=np.linalg.norm(np.diff(candidate,axis=0),axis=1)-bstep
        violation=float(np.max((np.linalg.norm(np.diff(corr,axis=0),axis=1)-budgets)[edges],initial=0.))
        reasons=[]
        if np.max(added[edges],initial=0.)>ceiling+1e-8:reasons.append('v3_added_step_ceiling')
        if violation>TEMPORAL['feasibility_tolerance_px']:reasons.append('correction_step_bound')
        if reversal_indices(base_xy,candidate):reasons.append('new_reversal')
        if not spatial_check(candidate):reasons.append('spatial_guard')
        trials.append(dict(weight=weight,rejections=reasons))
        if not reasons:chosen=candidate;alpha=weight;break
    return chosen,dict(weight=alpha,v3_max_added_step_ceiling_px=ceiling,trials=trials,
                      status='accepted' if alpha else 'fallback_to_v3')


def fuse_candidates(base,v1,variants,quality,width,height):
    old,old_audit=fuse_v3(base,v1,variants,width,height)
    inputs,evidence=extend_candidates(base,v1,variants,quality,width,height)
    if not evidence['outer_image_admissions']:
        return deepcopy(old),dict(status='NO_OUTER_EXTENSION',changed_frames=old_audit['changed_frames'],
            outer_image_admissions=[],evidence=evidence,blend=dict(weight=0,status='identical_v3'))
    proposal,proposal_audit=smooth_candidates(base,inputs,width,height)
    valid=np.array([bool(f.get('landmarks')) for f in base]);times=np.array([f['t'] for f in base])
    def coords(ff):return np.array([np.array(f['landmarks'][14][:2])*[width,height] if f.get('landmarks') else np.zeros(2) for f in ff])
    b,o,p=coords(base),coords(old),coords(proposal)
    budgets=TEMPORAL['correction_step_fraction']*np.linalg.norm(np.diff(b,axis=0),axis=1)
    for i in range(len(budgets)):
        if not(valid[i] and valid[i+1]) or times[i+1]-times[i]>TEMPORAL['max_source_gap_seconds']+1e-5:budgets[i]=0
    result,blend=constrained_blend(b,o,p,valid,budgets,lambda xy:spatial_ok(base,inputs,xy,width,height))
    out=deepcopy(base);changed=[]
    for i,f in enumerate(out):
        applied=bool(valid[i] and np.linalg.norm(result[i]-b[i])>1e-8)
        if applied:f['landmarks'][14][:2]=(result[i]/[width,height]).tolist();changed.append(i)
        f['offline_elbow_temporal_v4']=dict(applied=applied,coordinate_source='temporal_fusion_estimate' if applied else 'unchanged_baseline',
            measurement_approved=False,uses_future_context=True,outer_image_evidence=i in evidence['outer_image_admissions'],
            final_correction_px=(result[i]-b[i]).tolist(),v3_to_proposal_weight=blend['weight'])
    return out,dict(status='OFFLINE_TEMPORAL_ESTIMATE',changed_frames=changed,
        outer_image_admissions=evidence['outer_image_admissions'],evidence=evidence,blend=blend,
        proposal_temporal_audit=proposal_audit,production_promoted=False)
