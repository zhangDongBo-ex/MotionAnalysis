"""Offline elbow risk/clearance experiment. No labels, clip IDs or frame windows.

Pose depth and crop agreement are risk proxies, never physical visibility proof.
Only elbow display decisions change; the stored pose and all other joints stay intact.
"""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import JOINT_MAP,RULES as V6
from scripts.joint_availability_v7 import RULES as V7,geometry,gate
from scripts.joint_availability_v7_3 import evidence_sequence,exterior_distance
from scripts.joint_availability_v7_5_1 import release_rear_shoulders
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.6-elbow-experiment',modes=['guard','foreground','image_confidence'],
    short_forearm_torso=V7['depth_margin_torso'],depth_margin_torso=V7['depth_margin_torso'],
    image_peak=V7['strong_peak'],image_spread_torso=V7['strong_spread_torso'],image_agreement_torso=V7['strong_agreement_torso'],
    reverse_agreement_torso=V7['strong_reverse_agreement_torso'],confidence=V6['confidence'],risk_confidence=V7['min_image_supported_confidence'],
    uses_future_context=True,coordinate_updates=False,measurement_approved=False,
    scope='Seen-label development. Same-model image variants are correlated. No calibrated occlusion probability.')


def image_support(frame,observations,width,height,torso,j):
    if len(observations)!=5 or torso<=0:return False,{}
    k=JOINT_MAP[j];pts=[];scores=[]
    for o in observations:
        p=np.asarray(o.get('keypoints'),float);s=np.asarray(o.get('scores'),float)
        if p.shape!=(133,2) or s.shape!=(133,) or not np.isfinite(p[k]).all() or not np.isfinite(s[k]):return False,{}
        if np.any(p[k]<0) or np.any(p[k]>=[width,height]):return False,{}
        pts.append(p[k]);scores.append(float(s[k]))
    xy=np.asarray(frame['landmarks'][j][:2])*[width,height]
    spread=max(float(np.linalg.norm(a-b)/torso) for a in pts for b in pts)
    agreement=max(float(np.linalg.norm(p-xy)/torso) for p in pts)
    checks=dict(five_view_min_peak=min(scores),five_view_spread_torso=spread,five_view_agreement_torso=agreement)
    return bool(min(scores)>=RULES['image_peak'] and spread<=RULES['image_spread_torso'] and agreement<=RULES['image_agreement_torso']),checks


def adjust_frame(ev,frame,reverse,observations,width,height,crop_width_px,mode):
    if mode not in RULES['modes']:raise ValueError('Unknown mode')
    out=deepcopy(ev);geo=geometry(frame,reverse,width,height,crop_width_px)
    if geo is None:return out
    p,b,xy,bxy,torso,zscale=geo
    for j,wrist in [(13,15),(14,16)]:
        r=out[str(j)];c=r['checks'];reasons=r['reasons']
        supported,checks=image_support(frame,observations,width,height,torso,j);c.update(checks)
        reverse_error=float(np.linalg.norm(xy[j]-bxy[j])/torso)
        projected=[float(np.linalg.norm(q[j]-q[wrist])/torso) for q in (xy,bxy)]
        image_lengths=[]
        for o in observations:
            q=np.asarray(o.get('keypoints'),float);s=np.asarray(o.get('scores'),float);k,l=JOINT_MAP[j],JOINT_MAP[wrist]
            if q.shape!=(133,2) or s.shape!=(133,) or not np.isfinite(q[[k,l]]).all() or not np.isfinite(s[[k,l]]).all() or min(s[k],s[l])<V6['peak']:
                image_lengths=[];break
            image_lengths.append(float(np.linalg.norm(q[k]-q[l])/torso))
        depth=[float((q[j,2]-q[wrist,2])*zscale) for q in (p,b)]
        behind=c.get('depth_behind_front_torso',[])
        risk=bool(len(image_lengths)==5 and max(projected+image_lengths)<=RULES['short_forearm_torso'] and
            min(p[[j,wrist],3].min(),b[[j,wrist],3].min())>=RULES['risk_confidence'] and
            all(d>length+RULES['depth_margin_torso'] for d,length in zip(depth,projected)) and
            len(behind)==2 and min(behind)>RULES['depth_margin_torso'])
        c.update(short_forearm_projection_torso=projected,short_forearm_image_lengths_torso=image_lengths,elbow_behind_wrist_torso=depth,foreshortened_forearm_risk=risk)
        if risk:
            reasons.append('foreshortened_forearm_depth_overlap_risk');r['evidence_supported']=False;r['strong_exterior_evidence']=False
            continue
        strong=bool(supported and reverse_error<=RULES['reverse_agreement_torso'])
        foreground=bool(strong and min(p[j,3],b[j,3])>=RULES['confidence'] and len(behind)==2 and max(behind)<-RULES['depth_margin_torso'])
        overlap_reasons={'torso_overlap_risk','torso_core_overlap_risk','elbow_occlusion_clearance_unconfirmed'}
        if mode in ('foreground','image_confidence') and foreground and reasons and set(reasons)<=overlap_reasons:
            r['evidence_adjustments'].append('torso_projection_cleared_by_five_view_and_bidirectional_foreground_evidence')
            reasons.clear();r['evidence_supported']=True
            # Keep ordinary recovery timing: foreground clearance is not exterior evidence.
            r['strong_exterior_evidence']=False
        if mode=='image_confidence' and strong and reasons==['low_joint_confidence'] and max(p[j,3],b[j,3])>=RULES['confidence']:
            k=JOINT_MAP[j];points=[xy[j],bxy[j]]+[np.asarray(o['keypoints'][k]) for o in observations]
            distances=[exterior_distance(pt,xy[[11,12,24,23]],torso) for pt in points]
            exterior=all(d is not None and d>V7['torso_band_torso'] for d in distances)
            c['five_view_exterior_distances']=distances
            if exterior:
                reasons.clear();r['evidence_supported']=True;r['strong_exterior_evidence']=False
                r['evidence_adjustments'].append('low_confidence_cleared_by_five_view_exterior_and_one_confident_tracker')
    return out


def annotate(frames,variants,quality,reverse,width,height,crop_width_px,local_variants,mode):
    times=[f['t'] for f in frames]
    if len(local_variants)!=2 or any([f['t'] for f in v]!=times for v in local_variants):raise ValueError('Aligned local image observations required')
    original,risks=evidence_sequence(frames,variants,quality,reverse,width,height,crop_width_px)
    evidence,releases=release_rear_shoulders(original,frames,reverse,width,height,crop_width_px,local_variants,'entry')
    adjusted=[adjust_frame(ev,f,reverse[i],[v[i] for v in variants+local_variants],width,height,crop_width_px,mode) for i,(ev,f) in enumerate(zip(evidence,frames))]
    rows,events,removed=gate(adjusted,times);adapter=deepcopy(frames)
    for f,row in zip(adapter,rows):
        for key,r in row.items():r['review_xy']=f['landmarks'][int(key)][:2] if r['review_available'] else None
        f['joint_availability_v7']=row
    filtered,display_removed=stable_review(adapter);out=deepcopy(frames)
    for f,row,ff in zip(out,rows,filtered):
        # Preserve all shoulder/wrist records byte-for-byte; this experiment is elbow-only.
        raw=deepcopy(f['joint_availability_v7_5_1']);review=deepcopy(f['joint_review_v7_5_1'])
        for key in ('13','14'):raw[key]=row[key];review[key]=ff['joint_review_v7_1'][key]
        f['joint_availability_v7_6']=raw;f['joint_review_v7_6']=review
    return out,dict(risk_events=risks,release_events=releases,gate_events=events,removed_weak_runs=removed,removed_display_runs=display_removed)
