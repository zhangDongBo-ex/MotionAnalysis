"""Offline rear-view shoulder risk and uncertainty-aware elbow clearance."""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import JOINT_MAP,RULES as V6
from scripts.joint_availability_v7 import RULES as V7,frame_evidence_v7,geometry,gate
from scripts.joint_review_stability_v7_1 import stable_review

RULES=dict(policy='joint-availability-v7.3',shoulder_enter_margin_torso=V7['depth_margin_torso'],
    shoulder_exit_margin_torso=V7['depth_margin_torso'],elbow_front_clearance_torso=V7['depth_margin_torso'],
    elbow_reverse_agreement_torso=2*V7['strong_reverse_agreement_torso'],
    min_clearance_confidence=V7['min_image_supported_confidence'],
    elbow_latch_triggers=['torso_overlap_risk','torso_core_overlap_risk','torso_depth_overlap_risk'],
    clearance='V7.2 exterior/foreground clearance, or consecutive strong adaptive exterior evidence followed by inherited recovery confirmation.',
    gap_policy='Keep unresolved occlusion risk across time gaps; recovery confirmation resets in the inherited gate.',
    display_filter='Frozen V7.1 minimum run filter, no strong short-run exceptions',
    coordinate_updates=False,measurement_approved=False,uses_future_context=True,
    rear_face_margin_torso=V7['depth_margin_torso'],adaptive_floor_torso=V7['strong_agreement_torso'],
    adaptive_confirmation_frames=2,adaptive_confirmation_seconds=1/60,
    scope='Seen-clip development, estimated depth is only risk evidence; no physical-visibility guarantee.')


def exterior_distance(point,polygon,torso):
    """Signed distance outside a convex torso polygon, normalized by torso length.

    Winding-independent; inside is negative. Degenerate/nonconvex geometry fails closed.
    """
    edges=np.roll(polygon,-1,axis=0)-polygon;lengths=np.linalg.norm(edges,axis=1)
    area=np.sum(polygon[:,0]*np.roll(polygon[:,1],-1)-polygon[:,1]*np.roll(polygon[:,0],-1))
    if min(lengths)<1e-6 or abs(area)<1e-6 or torso<=0:return None
    cross=edges[:,0]*np.roll(edges[:,1],-1)-edges[:,1]*np.roll(edges[:,0],-1)
    if np.any(np.sign(area)*cross<=0):return None
    delta=point-polygon
    signed=np.sign(area)*(edges[:,0]*delta[:,1]-edges[:,1]*delta[:,0])/lengths
    return float(-min(signed)/torso)


def adaptive_clearance(ev,j,observations,geo):
    """Strong exterior image evidence with a margin enlarged by disagreement.

    This is an experimental visibility-risk proxy, not a calibrated uncertainty bound.
    It never weakens an existing hard image/occlusion failure.
    """
    if geo is None:return False,{}
    p,b,xy,bxy,torso,zscale=geo;r=ev[str(j)];c=r['checks'];k=JOINT_MAP[j]
    if not r['evidence_supported']:return False,{}
    image=np.asarray([o.get('keypoints') for o in observations],dtype=float)
    if image.shape!=(3,133,2) or not np.isfinite(image[:,k]).all():return False,{}
    reverse=float(np.linalg.norm(xy[j]-bxy[j])/torso)
    points=[xy[j],bxy[j],*image[:,k]]
    distances=[exterior_distance(pt,xy[[11,12,24,23]],torso) for pt in points]
    margin=RULES['adaptive_floor_torso']+max(c.get('baseline_agreement_torso',float('inf')),reverse)+c.get('spread_torso',float('inf'))
    depths=c.get('depth_behind_front_torso',[])
    strong=(min(p[j,3],b[j,3])>=V6['confidence'] and c.get('min_peak',0)>=V7['strong_peak'] and
        c.get('spread_torso',float('inf'))<=V7['strong_spread_torso'] and
        c.get('baseline_agreement_torso',float('inf'))<=V7['strong_agreement_torso'] and reverse<=V7['strong_reverse_agreement_torso'])
    ok=bool(strong and all(d is not None for d in distances) and min(distances)>margin and
        len(depths)==2 and max(depths)<=V7['depth_margin_torso'])
    return ok,dict(adaptive_exterior_distances=distances,adaptive_margin_torso=margin if np.isfinite(margin) else None,
        adaptive_strong_image=bool(strong),adaptive_clearance_supported=ok)


def evidence_sequence(frames,variants,quality,reverse,width,height,crop_width_px):
    n=len(frames)
    if len(variants)!=3 or len(quality)!=n or len(reverse)!=n or any(len(v)!=n for v in variants):raise ValueError('Aligned inputs required')
    times=[f['t'] for f in frames]
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Increasing finite timestamps required')
    if any([f['t'] for f in v]!=times for v in variants+[reverse]):raise ValueError('Input timestamps must match')
    if not np.isfinite(crop_width_px) or crop_width_px<=0:raise ValueError('Valid inference crop width required')
    shoulder={11:False,12:False};rear={11:False,12:False};elbow={13:False,14:False};clear_run={13:[],14:[]};out=[];events=[]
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
                # A broad projected shoulder span does not establish that a far
                # shoulder is visible when face/torso depth suggests a rear view.
                face_ok=min(p[0,3],b[0,3])>=V6['confidence']
                face_depth=[float((q[0,2]-(q[11,2]+q[12,2])/2)*zscale) for q in (p,b)]
                rear_before=rear[j]
                if face_ok and min(face_depth)>RULES['rear_face_margin_torso'] and min(depths)>V7['depth_margin_torso']:rear[j]=True
                elif max(depths)<0 or (face_ok and max(face_depth)<-RULES['rear_face_margin_torso']):rear[j]=False
                if rear[j]:r['reasons'].append('rear_view_far_shoulder_risk')
                if rear[j]!=rear_before:events.append(dict(index=i,joint=j,event='rear_shoulder_risk_enter' if rear[j] else 'rear_shoulder_risk_clear'))
                r['checks'].update(face_depth_from_shoulder_mid=face_depth,rear_shoulder_risk_latched=rear[j])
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
            adaptive,diagnostic=adaptive_clearance(ev,j,[v[i] for v in variants],geo)
            r['checks'].update(diagnostic)
            gap=i>0 and times[i]-times[i-1]>V7['max_gap_seconds']+1e-5
            if not adaptive or gap:clear_run[j]=[]
            if adaptive:clear_run[j].append(i)
            confirmed=(len(clear_run[j])>=RULES['adaptive_confirmation_frames'] and
                times[i]-times[clear_run[j][0]]>=RULES['adaptive_confirmation_seconds']-1e-5)
            if adaptive:r['strong_exterior_evidence']=True
            if elbow[j] and (clear or confirmed):elbow[j]=False
            r['checks']['adaptive_clearance_confirmed']=bool(confirmed)
            if elbow[j]!=was and not elbow[j] and confirmed:r['evidence_adjustments'].append('elbow_released_by_confirmed_adaptive_exterior_evidence')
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
        f['joint_availability_v7_3']=row
        f['joint_review_v7_3']=filtered_frame['joint_review_v7_1']
    return out,dict(risk_events=events,gate_events=gate_events,removed_weak_runs=removed,removed_display_runs=display_removed)
