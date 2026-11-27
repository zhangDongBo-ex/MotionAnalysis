"""Offline shoulder hysteresis and elbow occlusion clearance, preserving coordinates."""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import JOINT_MAP
from scripts.joint_availability_v7 import RULES as V7,frame_evidence_v7,geometry,gate
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.2',shoulder_enter_margin_torso=V7['depth_margin_torso'],
    shoulder_exit_margin_torso=V7['depth_margin_torso'],elbow_front_clearance_torso=V7['depth_margin_torso'],
    elbow_reverse_agreement_torso=2*V7['strong_reverse_agreement_torso'],
    min_clearance_confidence=V7['min_image_supported_confidence'],
    elbow_latch_triggers=['torso_overlap_risk','torso_core_overlap_risk','torso_depth_overlap_risk'],
    clearance='Supported image evidence plus reliable forward/reverse context, and exterior projection or consistent foreground depth.',
    gap_policy='Keep unresolved occlusion risk across time gaps; recovery confirmation resets in the inherited gate.',
    display_filter='Frozen V7.1 minimum run filter, no strong short-run exceptions',
    coordinate_updates=False,measurement_approved=False,uses_future_context=True,
    scope='Seen-clip development, estimated depth is only risk evidence; no physical-visibility guarantee.')


def evidence_sequence(frames,variants,quality,reverse,width,height,crop_width_px):
    n=len(frames)
    if len(variants)!=3 or len(quality)!=n or len(reverse)!=n or any(len(v)!=n for v in variants):raise ValueError('Aligned inputs required')
    times=[f['t'] for f in frames]
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Increasing finite timestamps required')
    if any([f['t'] for f in v]!=times for v in variants+[reverse]):raise ValueError('Input timestamps must match')
    if not np.isfinite(crop_width_px) or crop_width_px<=0:raise ValueError('Valid inference crop width required')
    shoulder={11:False,12:False};elbow={13:False,14:False};out=[];events=[]
    for i,f in enumerate(frames):
        ev=frame_evidence_v7(f,[v[i] for v in variants],quality[i],reverse[i],width,height,crop_width_px)
        geo=geometry(f,reverse[i],width,height,crop_width_px)
        if geo:
            p,b,xy,bxy,torso,zscale=geo
            spans=[float(np.linalg.norm(q[11]-q[12])/torso) for q in (xy,bxy)]
            for j,other in ((11,12),(12,11)):
                r=ev[str(j)];depths=[float((q[j,2]-q[other,2])*zscale) for q in (p,b)]
                excess=[d-s for d,s in zip(depths,spans)];was=shoulder[j]
                if min(excess)>RULES['shoulder_enter_margin_torso']:shoulder[j]=True
                elif max(excess)<-RULES['shoulder_exit_margin_torso']:shoulder[j]=False
                if shoulder[j]!=was:events.append(dict(index=i,joint=j,event='shoulder_risk_enter' if shoulder[j] else 'shoulder_risk_clear'))
                if 'far_shoulder_self_occlusion_risk' in r['reasons']:
                    r['reasons'].remove('far_shoulder_self_occlusion_risk')
                    r['evidence_adjustments'].append('far_shoulder_rule_replaced_by_hysteresis')
                if shoulder[j]:r['reasons'].append('far_shoulder_hysteresis_risk')
                r['checks'].update(shoulder_depth_excess_torso=excess,shoulder_risk_latched=shoulder[j])
                r['evidence_supported']=not r['reasons']
        for j in (13,14):
            r=ev[str(j)];trigger=any(x in r['reasons'] for x in RULES['elbow_latch_triggers']);was=elbow[j]
            if trigger:elbow[j]=True
            clear=False;context=False
            if geo:
                p,b,xy,bxy,torso,zscale=geo
                context=(min(p[j,3],b[j,3])>=RULES['min_clearance_confidence'] and
                    np.linalg.norm(xy[j]-bxy[j])/torso<=RULES['elbow_reverse_agreement_torso'])
                depths=r['checks'].get('depth_behind_front_torso',[])
                exterior=r['checks'].get('torso_expanded_band') is False
                foreground=len(depths)==2 and max(depths)<-RULES['elbow_front_clearance_torso']
                clear=bool(context and r['evidence_supported'] and (exterior or foreground))
            if elbow[j] and clear:elbow[j]=False
            if elbow[j] and not trigger:
                r['reasons'].append('elbow_occlusion_clearance_unconfirmed')
                r['evidence_supported']=False;r['strong_exterior_evidence']=False
            r['checks'].update(elbow_risk_latched=elbow[j],elbow_clearance_context=bool(context),elbow_positive_clearance=clear)
            if elbow[j]!=was:events.append(dict(index=i,joint=j,event='elbow_risk_enter' if elbow[j] else 'elbow_risk_clear'))
        out.append(ev)
    return out,events


def annotate(frames,variants,quality,reverse,width,height,crop_width_px):
    evidence,events=evidence_sequence(frames,variants,quality,reverse,width,height,crop_width_px)
    rows,gate_events,removed=gate(evidence,[f['t'] for f in frames])
    # Use the frozen display filter via a transient adapter; archived V7 fields
    # on caller frames are never overwritten in the returned data.
    adapted=deepcopy(frames)
    for f,row in zip(adapted,rows):
        for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
        f['joint_availability_v7']=row
    filtered,display_removed=stable_review(adapted);out=deepcopy(frames)
    for f,row,filtered_frame in zip(out,rows,filtered):
        f['joint_availability_v7_2']=row
        f['joint_review_v7_2']=filtered_frame['joint_review_v7_1']
    return out,dict(risk_events=events,gate_events=gate_events,removed_weak_runs=removed,removed_display_runs=display_removed)
