"""Offline review segmentation at hard observation loss; never measurement approval.

V4's admitted image coordinates are unchanged. Within a review segment, no fade
is imposed toward an invalid neighbour. Raw invalid coordinates remain archived;
review coordinates are null. Statistics must compare V4/V5 on the SAME edges.
"""
from copy import deepcopy
import numpy as np
from scripts.elbow_candidate_policy import RULES as SPATIAL
from scripts.elbow_candidate_temporal_v2 import RULES as TEMPORAL, project_corrections
from scripts.elbow_candidate_temporal_v4 import extend_candidates, constrained_blend, spatial_ok

RULES=dict(policy='offline-elbow-segmented-v5',max_saturated_fraction=SPATIAL['max_saturated_fraction'],
    recovery_support_frames=SPATIAL['min_support_frames'],max_source_gap_seconds=TEMPORAL['max_source_gap_seconds'],
    recovery_evidence='V4 image admission or original V1 eligible evidence on consecutive frames',
    masks_are_review_only=True,measurement_approved=False,
    invalid_coordinates='archived unchanged, review_xy=null',
    valid_edge_ceiling='V4 maximum added step on exactly the same segment edges',
    temporal_rules=TEMPORAL)


def segment_reviews(base,inputs,quality):
    if len(base)!=len(inputs) or len(base)!=len(quality):raise ValueError('Exact lengths required')
    times=np.array([f['t'] for f in base],dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Finite increasing times required')
    mask=np.ones(len(base),dtype=bool);reasons=[[] for _ in base];waiting=False;streak=[]
    for i,(f,inp,q) in enumerate(zip(base,inputs,quality)):
        if not np.isfinite(q['saturated_fraction']) or not 0<=q['saturated_fraction']<=1:raise ValueError('Invalid saturation')
        points=f.get('landmarks')
        hard=[]
        if not points:hard.append('pose_missing')
        elif np.asarray(points).shape!=(33,4) or not np.isfinite(points).all():hard.append('pose_nonfinite')
        if f.get('quality',{}).get('excluded'):hard.append('existing_quality_excluded')
        if q['saturated_fraction']>RULES['max_saturated_fraction']:hard.append('overexposed')
        gap=i>0 and times[i]-times[i-1]>RULES['max_source_gap_seconds']+1e-5
        if gap:waiting=True;streak=[]
        if hard:
            mask[i]=False;reasons[i]=hard;waiting=True;streak=[];continue
        if waiting:
            evidence=inp.get('offline_elbow_candidate',{})
            supported=bool(evidence.get('applied') or evidence.get('eligible'))
            if supported:streak.append(i)
            else:streak=[]
            mask[i]=False;reasons[i]=['recovery_unconfirmed']
            if len(streak)>=RULES['recovery_support_frames']:
                # Offline confirmation: reopen from the first supported frame,
                # but never draw or measure an edge across the invalid interval.
                for j in streak:mask[j]=True;reasons[j]=[]
                waiting=False;streak=[]
    segments=[];i=0
    while i<len(mask):
        if not mask[i]:i+=1;continue
        start=i
        while i+1<len(mask) and mask[i+1] and times[i+1]-times[i]<=RULES['max_source_gap_seconds']+1e-5:i+=1
        segments.append([start,i]);i+=1
    return mask,reasons,segments


def smooth_open_segment(base,inputs,width,height,open_left,open_right):
    n=len(base);times=np.array([f['t'] for f in base]);b=np.array([f['landmarks'][14][:2] for f in base])*[width,height]
    raw=(np.array([f['landmarks'][14][:2] for f in inputs])*[width,height])-b
    movable=np.array([bool(f.get('offline_elbow_candidate',{}).get('applied')) for f in inputs])
    target=np.zeros_like(raw);i=0
    while i<n:
        if not movable[i]:i+=1;continue
        start=i
        while i+1<n and movable[i+1]:i+=1
        end=i
        for j in range(start,end+1):
            neighbours=[k for k in range(start,end+1) if abs(times[k]-times[j])<=TEMPORAL['smoothing_half_window_seconds']+1e-5]
            weights=np.array([max(0.,1-abs(times[k]-times[j])/(TEMPORAL['smoothing_half_window_seconds']+1/30)) for k in neighbours])
            filtered=np.average(raw[neighbours],axis=0,weights=weights)
            left=1. if start==0 and open_left else ((times[j]-times[start-1])/TEMPORAL['fade_seconds'] if start>0 else 0.)
            right=1. if end==n-1 and open_right else ((times[end+1]-times[j])/TEMPORAL['fade_seconds'] if end<n-1 else 0.)
            u=min(1.,left,right);target[j]=filtered*u*u*(3-2*u)
        i+=1
    budgets=TEMPORAL['correction_step_fraction']*np.linalg.norm(np.diff(b,axis=0),axis=1)
    d,solver=project_corrections(target,movable,budgets)
    return b+d,budgets,dict(projection=solver,target_correction_px=target.tolist())


def fuse_candidates(base,v1,variants,quality,v4,width,height):
    if len(v4)!=len(base) or [f['t'] for f in v4]!=[f['t'] for f in base]:raise ValueError('V4 alignment mismatch')
    inputs,evidence=extend_candidates(base,v1,variants,quality,width,height)
    mask,reasons,segments=segment_reviews(base,inputs,quality)
    out=deepcopy(v4);audits=[];segment_ids=[None]*len(base)
    for sid,(start,end) in enumerate(segments):
        for i in range(start,end+1):segment_ids[i]=sid
        open_left=start>0;open_right=end<len(base)-1
        if end-start<2 or not(open_left or open_right):continue
        bb=base[start:end+1];ii=inputs[start:end+1];old=v4[start:end+1]
        if not any(f.get('offline_elbow_candidate',{}).get('applied') for f in ii):continue
        b=np.array([f['landmarks'][14][:2] for f in bb])*[width,height]
        o=np.array([f['landmarks'][14][:2] for f in old])*[width,height]
        proposal,budgets,solver=smooth_open_segment(bb,ii,width,height,open_left,open_right)
        selected,blend=constrained_blend(b,o,proposal,np.ones(len(bb),dtype=bool),budgets,
            lambda xy:spatial_ok(bb,ii,xy,width,height))
        for j,xy in enumerate(selected):
            if np.linalg.norm(xy-o[j])>1e-10:out[start+j]['landmarks'][14][:2]=(xy/[width,height]).tolist()
        audits.append(dict(segment_id=sid,start=start,end=end,open_left=open_left,open_right=open_right,blend=blend,solver=solver))
    for i,f in enumerate(out):
        f['offline_elbow_segment_v5']=dict(review_valid=bool(mask[i]),reasons=reasons[i],segment_id=segment_ids[i],
            review_xy=f['landmarks'][14][:2] if mask[i] else None,measurement_approved=False,uses_future_context=True,
            coordinate_source='offline_temporal_estimate' if mask[i] else 'archived_only_not_reviewable')
    return out,dict(status='OFFLINE_SEGMENTED_REVIEW',segments=segments,invalid_frames=np.flatnonzero(~mask).tolist(),
        segment_audits=audits,image_admissions_unchanged_from_v4=True,production_promoted=False)
