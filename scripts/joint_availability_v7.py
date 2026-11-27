"""Development visibility-risk gate. No video IDs, labels, or coordinate edits.

Monocular depth is only a corroborating risk signal, not measured scene depth.
The reverse tracker uses future video context: this policy is OFFLINE ONLY.
"""
from copy import deepcopy
import numpy as np
from scripts.joint_availability_v6 import JOINT_MAP,RULES as V6,frame_evidence,inside_torso

RULES=dict(policy='joint-availability-v7-experimental',
    depth_margin_torso=V6['agreement_torso'],torso_band_torso=V6['agreement_torso'],
    far_shoulder_depth_exceeds_projected_span=True,
    strong_peak=1.5*V6['peak'],strong_spread_torso=V6['spread_torso']/2,
    strong_agreement_torso=V6['agreement_torso']/2,min_image_supported_confidence=.5,
    strong_reverse_agreement_torso=V6['agreement_torso']/2,
    fast_confirmation_frames=2,fast_confirmation_seconds=1/60,
    ordinary_confirmation_frames=V6['recovery_frames'],ordinary_confirmation_seconds=V6['recovery_seconds'],
    max_gap_seconds=V6['max_gap_seconds'],minimum_run_frames=V6['recovery_frames'],minimum_run_seconds=V6['recovery_seconds'],
    short_run_exception='Every displayed point has strong exterior image and reverse-tracker agreement',
    uses_future_context=True,coordinate_updates=False,measurement_approved=False,
    depth_semantics='Normalized MediaPipe z multiplied by inference crop width; smaller is closer; not calibrated geometry',
    reference='https://developers.google.com/edge/api/mediapipe/js/tasks-vision.normalizedlandmark')


def geometry(frame,reverse,width,height,crop_width_px):
    p=np.asarray(frame.get('landmarks'),dtype=float);b=np.asarray(reverse.get('landmarks'),dtype=float)
    if p.shape!=(33,4) or b.shape!=(33,4) or not np.isfinite(p).all() or not np.isfinite(b).all():return None
    xy=p[:,:2]*[width,height];bx=b[:,:2]*[width,height]
    torso=float(np.linalg.norm((xy[11]+xy[12]-xy[23]-xy[24])/2))
    if torso<V6['min_torso_px'] or min(p[[11,12,23,24],3])<V6['confidence'] or min(b[[11,12,23,24],3])<V6['confidence']:return None
    if max(np.linalg.norm(xy[j]-bx[j]) for j in (11,12,23,24))/torso>V6['agreement_torso']:return None
    return p,b,xy,bx,torso,crop_width_px/torso


def frame_evidence_v7(frame,observations,quality,reverse,width,height,crop_width_px,shoulders_only=False):
    evidence=frame_evidence(frame,observations,quality,width,height)
    geo=geometry(frame,reverse,width,height,crop_width_px)
    for r in evidence.values():r['strong_exterior_evidence']=False;r['evidence_adjustments']=[]
    if geo is None:
        # A missing depth context cannot safely release an occlusion risk.
        for j in (11,12):
            evidence[str(j)]['reasons'].append('shoulder_depth_context_unavailable')
            evidence[str(j)]['evidence_supported']=False
        return evidence
    p,b,xy,bx,torso,zscale=geo
    polygon=xy[[11,12,24,23]]
    shoulder_span=float(np.linalg.norm(xy[11]-xy[12])/torso)
    backward_span=float(np.linalg.norm(bx[11]-bx[12])/torso)
    depth_order=[float((q[11,2]-q[12,2])*zscale) for q in (p,b)]
    ambiguous_order=depth_order[0]*depth_order[1]<0 and max(abs(x) for x in depth_order)>RULES['depth_margin_torso']
    for j,other in [(11,12),(12,11)]:
        depths=[float((q[j,2]-q[other,2])*zscale) for q in (p,b)]
        r=evidence[str(j)];r['checks'].update(relative_shoulder_depth_torso=depths,projected_shoulder_span_torso=shoulder_span)
        if min(depths)>RULES['depth_margin_torso'] and depths[0]>shoulder_span and depths[1]>backward_span:
            r['reasons'].append('far_shoulder_self_occlusion_risk')
        if ambiguous_order:r['reasons'].append('shoulder_depth_order_ambiguous')
        r['evidence_supported']=not r['reasons']
    if shoulders_only:return evidence
    shoulder_mid=(xy[11]+xy[12])/2;hip_mid=(xy[23]+xy[24])/2;axis=hip_mid-shoulder_mid
    for j,k in JOINT_MAP.items():
        if j in (11,12):continue
        r=evidence[str(j)];reasons=r['reasons'];checks=r['checks'];adjust=r['evidence_adjustments']
        if any(o.get('keypoints') is None for o in observations) or len(observations)!=3:continue
        image=np.asarray([o['keypoints'] for o in observations],dtype=float)
        if image.shape!=(3,133,2) or not np.isfinite(image[:,k]).all():continue
        points=[xy[j],np.median(image[:,k],axis=0)]
        strict_overlap=any(inside_torso(x,polygon,0.) for x in points)
        band=any(inside_torso(x,polygon,-RULES['torso_band_torso']*torso) for x in points)
        fraction=float(np.clip(np.dot(xy[j]-shoulder_mid,axis)/max(np.dot(axis,axis),1e-6),0,1))
        depths=[float((q[j,2]-((1-fraction)*min(q[11,2],q[12,2])+fraction*min(q[23,2],q[24,2])))*zscale) for q in (p,b)]
        reliable_depth=min(p[j,3],b[j,3])>=RULES['min_image_supported_confidence']
        checks.update(torso_core_overlap=strict_overlap,torso_expanded_band=band,depth_behind_front_torso=depths)
        if strict_overlap and 'torso_overlap_risk' not in reasons:reasons.append('torso_core_overlap_risk')
        if band and reliable_depth and min(depths)>RULES['depth_margin_torso']:reasons.append('torso_depth_overlap_risk')
        front_face=[]
        for q in (p,b):
            ids=[i for i in range(11) if q[i,3]>=V6['confidence']]
            front_face.append(float((min(q[ids,2])-q[j,2])*zscale) if len(ids)>=3 else float('-inf'))
        # Only override a projected head box when both trackers place the joint
        # distinctly in front of the face. All image checks still apply.
        if 'head_overlap_risk' in reasons and reliable_depth and min(front_face)>RULES['depth_margin_torso']:
            reasons.remove('head_overlap_risk');adjust.append('head_box_cleared_by_consistent_foreground_depth')
        checks['joint_in_front_of_face_torso']=[v if np.isfinite(v) else None for v in front_face]
        reverse_error=float(np.linalg.norm(xy[j]-bx[j])/torso)
        checks['reverse_agreement_torso']=reverse_error
        other_failures=[x for x in reasons if x!='low_joint_confidence']
        strong=(not other_failures and not band and p[j,3]>=RULES['min_image_supported_confidence'] and
            b[j,3]>=RULES['min_image_supported_confidence'] and checks.get('min_peak',0)>=RULES['strong_peak'] and
            checks.get('spread_torso',float('inf'))<=RULES['strong_spread_torso'] and
            checks.get('baseline_agreement_torso',float('inf'))<=RULES['strong_agreement_torso'] and
            reverse_error<=RULES['strong_reverse_agreement_torso'])
        if strong and 'low_joint_confidence' in reasons:
            reasons.remove('low_joint_confidence');adjust.append('low_confidence_but_strong_exterior_image_evidence')
        r['strong_exterior_evidence']=bool(strong);r['evidence_supported']=not reasons
    return evidence


def gate(evidence,times):
    times=np.asarray(times,dtype=float)
    if len(times)!=len(evidence) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Finite aligned increasing times required')
    state={str(j):dict(active=False,start=None,strong_start=None,count=0,strong_count=0,segment=-1) for j in JOINT_MAP}
    rows=[];events=[]
    for i,(ev,t) in enumerate(zip(evidence,times)):
        gap=i>0 and t-times[i-1]>RULES['max_gap_seconds']+1e-5;row={}
        for key,s in state.items():
            r=deepcopy(ev[key]);supported=r['evidence_supported'];strong=r['strong_exterior_evidence'];was=s['active']
            if gap or not supported:
                s.update(active=False,start=None,strong_start=None,count=0,strong_count=0)
                if was:events.append(dict(index=i,joint=int(key),event='exit',reasons=['source_time_gap'] if gap else r['reasons']))
            if supported and not s['active']:
                if s['start'] is None:s['start']=i
                s['count']+=1
                if strong:
                    if s['strong_start'] is None:s['strong_start']=i
                    s['strong_count']+=1
                else:s.update(strong_start=None,strong_count=0)
                normal=s['count']>=RULES['ordinary_confirmation_frames'] and t-times[s['start']]>=RULES['ordinary_confirmation_seconds']-1e-5
                fast=s['strong_count']>=RULES['fast_confirmation_frames'] and t-times[s['strong_start']]>=RULES['fast_confirmation_seconds']-1e-5 if s['strong_start'] is not None else False
                if normal or fast:
                    s['active']=True;s['segment']+=1
                    events.append(dict(index=i,joint=int(key),event='available',evidence_start=s['strong_start'] if fast else s['start'],mode='strong_exterior' if fast else 'ordinary'))
            r.update(review_available=s['active'],state='supported' if s['active'] else 'confirming' if supported else 'uncertain',
                segment_id=s['segment'] if s['active'] else None,measurement_approved=False,uses_future_context=True)
            if supported and not s['active']:r['reasons'].append('recovery_unconfirmed')
            if gap:r['reasons'].append('source_time_gap')
            row[key]=r
        rows.append(row)
    removed=[]
    for key in state:
        runs=[]
        for i,r in enumerate(rows):
            if r[key]['review_available']:
                if runs and i==runs[-1][1]+1 and r[key]['segment_id']==rows[i-1][key]['segment_id']:runs[-1][1]=i
                else:runs.append([i,i])
        for a,b in runs:
            short=b-a+1<RULES['minimum_run_frames'] or times[b]-times[a]<RULES['minimum_run_seconds']-1e-5
            if short and not all(rows[i][key]['strong_exterior_evidence'] for i in range(a,b+1)):
                removed.append(dict(joint=int(key),start=a,end=b))
                for i in range(a,b+1):
                    rows[i][key].update(review_available=False,state='uncertain',segment_id=None)
                    rows[i][key]['reasons'].append('short_weak_supported_run')
    return rows,events,removed


def annotate(frames,variants,quality,reverse,width,height,crop_width_px):
    n=len(frames)
    if len(variants)!=3 or len(quality)!=n or len(reverse)!=n or any(len(v)!=n for v in variants):raise ValueError('Aligned inputs required')
    if [f['t'] for f in reverse]!=[f['t'] for f in frames]:raise ValueError('Reverse timestamps mismatch')
    if not np.isfinite(crop_width_px) or crop_width_px<=0:raise ValueError('Valid inference crop width required for depth scale')
    evidence=[frame_evidence_v7(f,[v[i] for v in variants],quality[i],reverse[i],width,height,crop_width_px) for i,f in enumerate(frames)]
    rows,events,removed=gate(evidence,[f['t'] for f in frames]);out=deepcopy(frames)
    for f,row in zip(out,rows):
        for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
        f['joint_availability_v7']=row
    return out,dict(events=events,removed_short_runs=removed)
