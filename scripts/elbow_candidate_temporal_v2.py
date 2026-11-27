"""Offline temporal fusion of V1-admitted elbows, never new image evidence.

Keep the V1 mask and zero correction elsewhere. Project correction differences
onto balls sized by baseline motion. A final global contraction rejects any new
local direction reversal. No labels, source IDs or video-specific times enter.
"""
from copy import deepcopy
import numpy as np
from scripts.elbow_candidate_policy import RULES as SPATIAL_RULES

RULES = dict(policy='offline-elbow-temporal-v2', smoothing_half_window_seconds=2/30,
             fade_seconds=.1, correction_step_fraction=.5, max_source_gap_seconds=.05,
             projection_iterations=4000, projection_tolerance_px=1e-6,
             feasibility_tolerance_px=1e-5, reversal_tolerance_px2=1e-8,
             minimum_global_scale=.01)


def project_corrections(target, movable, budgets):
    """Dykstra projection onto adjacent difference balls with fixed zero nodes."""
    d=np.array(target,dtype=float).copy();d[~movable]=0
    dual=np.zeros((len(d)-1,2,2))
    converged=False
    for iteration in range(RULES['projection_iterations']):
        previous=d.copy()
        for j,budget in enumerate(budgets):
            y=d[j:j+2]+dual[j];z=y.copy()
            if not movable[j]:z[0]=0
            if not movable[j+1]:z[1]=0
            delta=z[1]-z[0];length=np.linalg.norm(delta)
            if length>budget:
                excess=delta*((length-budget)/length)
                if movable[j] and movable[j+1]:z[0]+=excess/2;z[1]-=excess/2
                elif movable[j]:z[0]+=excess
                elif movable[j+1]:z[1]-=excess
            dual[j]=y-z;d[j:j+2]=z
        violation=np.max(np.linalg.norm(np.diff(d,axis=0),axis=1)-budgets,initial=0.)
        if np.max(np.abs(d-previous),initial=0.)<RULES['projection_tolerance_px'] and violation<RULES['projection_tolerance_px']:
            converged=True;break
    # A solver timeout never permits a violated constraint. Uniform contraction
    # preserves the zero mask. A stationary edge with residual forces fallback.
    sizes=np.linalg.norm(np.diff(d,axis=0),axis=1)
    scale=min([1.]+[float(b/s) for b,s in zip(budgets,sizes) if s>b])
    d*=scale
    return d,dict(iterations=iteration+1,converged=converged,feasibility_scale=scale)


def reversal_indices(base, corrected):
    a,b=np.diff(base,axis=0),np.diff(corrected,axis=0)
    return [i+1 for i in range(len(a)-1)
            if np.dot(a[i],a[i+1])>=0 and np.dot(b[i],b[i+1]) < -RULES['reversal_tolerance_px2']]


def smooth_candidates(baseline, v1, width, height):
    if width<=0 or height<=0 or len(baseline)!=len(v1):raise ValueError('Dimensions/length')
    times=np.array([f['t'] for f in baseline],dtype=float)
    if not np.isfinite(times).all() or any(f['t']!=g['t'] for f,g in zip(baseline,v1)) or np.any(np.diff(times)<=0):
        raise ValueError('Exact increasing alignment required')
    out=deepcopy(baseline);n=len(out)
    if n<3:return out,dict(status='too_short',changed_frames=[])
    valid=np.array([bool(f.get('landmarks')) for f in baseline])
    base=np.zeros((n,2));raw=np.zeros((n,2));movable=np.zeros(n,dtype=bool)
    for i,(a,b) in enumerate(zip(baseline,v1)):
        if not valid[i]:
            if a.get('landmarks')!=b.get('landmarks'):raise ValueError('V1 cannot fill missing baseline')
            continue
        pa,pb=np.array(a['landmarks']),np.array(b['landmarks'])
        if pa.shape!=(33,4) or pb.shape!=(33,4) or not np.isfinite(pa).all() or not np.isfinite(pb).all():raise ValueError('Finite 33-point poses required')
        base[i]=pa[14,:2]*[width,height]
        raw[i]=(pb[14,:2]-pa[14,:2])*[width,height]
        if np.linalg.norm(raw[i])>0:
            if not b.get('offline_elbow_candidate',{}).get('applied'):raise ValueError('Unapproved V1 change')
            if pa[14,3]>=.6 or not np.array_equal(pa[14,2:],pb[14,2:]) or not np.array_equal(np.delete(pa,14,axis=0),np.delete(pb,14,axis=0)):
                raise ValueError('V1 must preserve confidence and all other joints')
            movable[i]=True
    # Missing detections and time gaps stop context propagation.
    for i in range(1,n):
        if not(valid[i-1] and valid[i]) or times[i]-times[i-1]>RULES['max_source_gap_seconds']+1e-5:
            movable[i-1:i+1]=False
    movable[0]=movable[-1]=False
    target=np.zeros_like(raw);runs=[];i=0
    while i<n:
        if not movable[i]:i+=1;continue
        start=i
        while i+1<n and movable[i+1]:i+=1
        end=i;runs.append([start,end])
        for j in range(start,end+1):
            neighbours=[k for k in range(start,end+1) if abs(times[k]-times[j])<=RULES['smoothing_half_window_seconds']+1e-5]
            weights=np.array([max(0.,1-abs(times[k]-times[j])/(RULES['smoothing_half_window_seconds']+1/30)) for k in neighbours])
            filtered=np.average(raw[neighbours],axis=0,weights=weights)
            u=min(1.,(times[j]-times[start-1])/RULES['fade_seconds'],(times[end+1]-times[j])/RULES['fade_seconds'])
            target[j]=filtered*u*u*(3-2*u)
        i+=1
    budgets=RULES['correction_step_fraction']*np.linalg.norm(np.diff(base,axis=0),axis=1)
    for i in range(n-1):
        if not(valid[i] and valid[i+1]) or times[i+1]-times[i]>RULES['max_source_gap_seconds']+1e-5:budgets[i]=0
    if not movable.any():
        correction=np.zeros_like(base);solver=dict(iterations=0,converged=True,feasibility_scale=1.)
    else:correction,solver=project_corrections(target,movable,budgets)
    # Scale all admitted segments together: neighbouring segment endpoints can
    # interact across a one-frame rejected gap. This avoids coupled regressions.
    scale=1.
    while reversal_indices(base,base+scale*correction) and scale>=RULES['minimum_global_scale']:scale*=.5
    if scale<RULES['minimum_global_scale']:scale=0.
    correction*=scale
    spatial_failures=[]
    for i in np.flatnonzero(np.linalg.norm(correction,axis=1)>1e-8):
        checks=v1[i]['offline_elbow_candidate'].get('checks',{})
        if 'torso_px' not in checks or 'head_exclusion_box' not in checks:
            spatial_failures.append(dict(index=int(i),reason='missing_spatial_context'));continue
        xy=base[i]+correction[i];torso=checks['torso_px'];box=checks['head_exclusion_box']
        reasons=[]
        if np.any(xy<0) or np.any(xy>=[width,height]):reasons.append('out_of_frame')
        if np.all(xy>=box[:2]) and np.all(xy<=box[2:]):reasons.append('head_overlap')
        opposite=baseline[i]['landmarks'][13]
        if opposite[3]>=.6 and np.linalg.norm(xy-np.array(opposite[:2])*[width,height])<SPATIAL_RULES['min_opposite_elbow_separation_torso']*torso:
            reasons.append('near_opposite_elbow')
        if np.linalg.norm(correction[i])>SPATIAL_RULES['max_elbow_correction_torso']*torso:reasons.append('excessive_correction')
        spatial_failures.extend(dict(index=int(i),reason=r) for r in reasons)
    # Do not zero isolated points after temporal projection: that would create
    # new boundaries. Conservative clip fallback keeps all constraints intact.
    if spatial_failures:correction[:]=0
    if np.max(np.linalg.norm(np.diff(correction,axis=0),axis=1)-budgets,initial=0.)>RULES['feasibility_tolerance_px']:
        raise ValueError('Correction step bound violated')
    if reversal_indices(base,base+correction):raise ValueError('New reversal survived')
    assert np.all(correction[~movable]==0)
    changed=[]
    for i,o in enumerate(out):
        applied=bool(np.linalg.norm(correction[i])>1e-8)
        if applied:
            o['landmarks'][14][:2]=((base[i]+correction[i])/[width,height]).tolist();changed.append(i)
        o['offline_elbow_temporal']=dict(applied=applied,v1_admitted=bool(movable[i]),
            raw_image_correction_px=raw[i].tolist(),smoothed_target_px=target[i].tolist(),
            final_correction_px=correction[i].tolist(),coordinate_source='temporal_fusion_estimate' if applied else 'unchanged_baseline',
            measurement_approved=False,uses_future_context=True)
    return out,dict(status='OFFLINE_TEMPORAL_ESTIMATE',changed_frames=changed,runs=runs,
        projection=solver,global_reversal_scale=scale,new_reversals=[],
        post_fusion_spatial_failures=spatial_failures,
        max_correction_step_excess_px=float(np.max(np.linalg.norm(np.diff(correction,axis=0),axis=1)-budgets,initial=0.)),
        no_new_spatial_admissions=True)
