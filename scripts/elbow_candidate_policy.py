"""Offline low-confidence elbow candidates. No production imports this policy.

Inputs contain no video IDs, human labels, or hand-picked frame windows. Scores
are never promoted. All replacements are current-image RTMW original points;
uncertain run boundaries reject a run rather than interpolating coordinates.
"""
from copy import deepcopy
import itertools
import numpy as np

RULES = dict(policy='offline-elbow-observation-v1', baseline_confidence=.6,
    min_simcc_peak=2.5, min_torso_px=20., max_transform_spread_torso=.05,
    max_anchor_disagreement_torso=.20, max_elbow_correction_torso=.25,
    min_opposite_elbow_separation_torso=.15, max_wrist_root_distance_torso=.08,
    min_segment_torso=.08, max_segment_torso=1.2, head_margin_torso=.08,
    max_luminance_step=30., max_saturated_fraction=.25,
    max_source_gap_seconds=.05, min_support_frames=3,
    max_correction_step_torso=.04, max_added_step_torso=.04)


def screen_frame(frame, observations, width, height, image_quality):
    r = RULES
    audit = dict(eligible=False, failures=[], checks={})
    fail = audit['failures'].append
    points = frame.get('landmarks')
    if not points or len(points) != 33:
        fail('baseline_missing'); return audit
    p = np.array(points,dtype=float)
    if p.shape!=(33,4) or not np.isfinite(p).all():
        fail('baseline_nonfinite'); return audit
    if p[14,3] >= r['baseline_confidence']:
        fail('retain_confident_baseline'); return audit
    if frame.get('quality',{}).get('excluded'):
        fail('baseline_quality_rejected'); return audit
    anchors=[11,12,23,24]
    if min(p[anchors,3]) < r['baseline_confidence']:
        fail('body_anchors_unavailable'); return audit
    body=p[:,:2]*[width,height]
    torso=float(np.linalg.norm((body[11]+body[12]-body[23]-body[24])/2))
    if torso < r['min_torso_px']:
        fail('small_torso'); return audit
    audit['checks']['torso_px']=torso
    if image_quality['max_adjacent_luminance_step'] > r['max_luminance_step']:
        fail('illumination_jump')
    if image_quality['saturated_fraction'] > r['max_saturated_fraction']:
        fail('overexposed')
    if len(observations)!=3:
        raise ValueError('Three RTMW variants required')
    xy, scores = [], []
    for obs in observations:
        if obs.get('keypoints') is None or obs.get('scores') is None:
            fail('rtmw_missing'); return audit
        a,s=np.array(obs['keypoints'],dtype=float),np.array(obs['scores'],dtype=float)
        if a.shape!=(133,2) or s.shape!=(133,):
            raise ValueError('COCO WholeBody 133 required')
        if not np.isfinite(a[[5,6,7,8,9,10,112]]).all() or not np.isfinite(s[[5,6,7,8,9,10,112]]).all():
            fail('rtmw_nonfinite'); return audit
        xy.append(a);scores.append(s)
    xy,scores=np.array(xy),np.array(scores)
    ids=[5,6,7,8,9,10,112]
    peak=float(scores[:,ids].min())
    spread=max(float(np.linalg.norm(xy[a,ids]-xy[b,ids],axis=1).max()/torso)
               for a,b in itertools.combinations(range(3),2))
    candidate=xy[0,8]
    correction=float(np.linalg.norm(candidate-body[14])/torso)
    anchor_error=max(float(np.linalg.norm(v[k]-body[j])/torso)
                     for v in xy for k,j in [(5,11),(6,12),(7,13),(9,15),(10,16)]
                     if p[j,3]>=r['baseline_confidence'])
    separation=min(float(np.linalg.norm(v[8]-v[7])/torso) for v in xy)
    opposite_distance=float(np.linalg.norm(candidate-body[13])/torso) if p[13,3]>=r['baseline_confidence'] else None
    root=max(float(np.linalg.norm(v[10]-v[112])/torso) for v in xy)
    lengths=[float(np.linalg.norm(v[a]-v[b])/torso) for v in xy for a,b in [(6,8),(8,10)]]
    checks=audit['checks']
    checks.update(min_peak=peak,transform_spread_torso=spread,anchor_disagreement_torso=anchor_error,
        elbow_correction_torso=correction,elbow_separation_torso=separation,
        opposite_baseline_elbow_distance_torso=opposite_distance,wrist_root_distance_torso=root,
        segment_min_torso=min(lengths),segment_max_torso=max(lengths))
    if peak<r['min_simcc_peak']:fail('weak_image_evidence')
    if spread>r['max_transform_spread_torso']:fail('transform_disagreement')
    if anchor_error>r['max_anchor_disagreement_torso']:fail('anchor_disagreement')
    if correction>r['max_elbow_correction_torso']:fail('excessive_correction')
    if separation<r['min_opposite_elbow_separation_torso']:fail('elbows_collapsed')
    if opposite_distance is not None and opposite_distance<r['min_opposite_elbow_separation_torso']:
        fail('near_opposite_elbow')
    if root>r['max_wrist_root_distance_torso']:fail('wrist_identity_disagreement')
    if min(lengths)<r['min_segment_torso'] or max(lengths)>r['max_segment_torso']:fail('arm_geometry')
    if any(np.any(v[[6,8,10]]<0) or np.any(v[[6,8,10]]>=[width,height]) for v in xy):fail('arm_out_of_frame')
    face=body[:11][p[:11,3]>=r['baseline_confidence']]
    if len(face)<3:
        fail('head_location_unavailable')
    else:
        lo,hi=face.min(axis=0)-r['head_margin_torso']*torso,face.max(axis=0)+r['head_margin_torso']*torso
        checks['head_exclusion_box']=[*lo.tolist(),*hi.tolist()]
        if any(np.all(v[8]>=lo) and np.all(v[8]<=hi) for v in xy):fail('head_overlap')
    audit.update(eligible=not audit['failures'],candidate_xy=candidate.tolist(),
                 measurement_approved=False,coordinate_source='RTMW_original_current_image')
    return audit


def select_candidates(frames, variants, width, height, image_quality):
    if width<=0 or height<=0 or len(variants)!=3 or len(image_quality)!=len(frames):
        raise ValueError('Dimensions, three variants and exact image quality required')
    times=[f['t'] for f in frames]
    if any(b<=a for a,b in zip(times,times[1:])) or any([f['t'] for f in v]!=times for v in variants):
        raise ValueError('Exact increasing frame alignment required')
    out=deepcopy(frames)
    audits=[screen_frame(f,[v[i] for v in variants],width,height,image_quality[i]) for i,f in enumerate(frames)]
    for j in set((0,len(frames)-1)) if frames else ():
        audits[j]['eligible']=False
        audits[j]['failures'].append('endpoint_retained')
    runs=[]; i=0
    while i<len(frames):
        if not audits[i]['eligible']:
            i+=1;continue
        start=i
        while i+1<len(frames) and audits[i+1]['eligible'] and times[i+1]-times[i]<=RULES['max_source_gap_seconds']+1e-5:
            i+=1
        end=i
        # Keep one observed baseline frame on both sides of each admitted run.
        run=dict(start=start,end=end,accepted=False,failures=[],steps=[])
        if end-start+1<RULES['min_support_frames']:run['failures'].append('short_support')
        if start==0 or end==len(frames)-1:run['failures'].append('missing_boundary_context')
        else:
            for j in range(start,end+2):
                prev,cur=frames[j-1],frames[j]
                if (cur['t']-prev['t']>RULES['max_source_gap_seconds']+1e-5
                        or not prev.get('landmarks') or not cur.get('landmarks')):
                    run['failures'].append('boundary_context_gap');continue
                a,b=np.array(prev['landmarks'][14][:2])*[width,height],np.array(cur['landmarks'][14][:2])*[width,height]
                aa=np.array(audits[j-1]['candidate_xy']) if start<=j-1<=end else a
                bb=np.array(audits[j]['candidate_xy']) if start<=j<=end else b
                torso=min(audits[k]['checks']['torso_px'] for k in (j-1,j) if start<=k<=end)
                correction_step=float(np.linalg.norm((bb-b)-(aa-a)))
                old_step,new_step=float(np.linalg.norm(b-a)),float(np.linalg.norm(bb-aa))
                fail=[]
                if correction_step>RULES['max_correction_step_torso']*torso:fail.append('correction_step')
                if new_step-old_step>RULES['max_added_step_torso']*torso:fail.append('added_step')
                run['failures'].extend(fail)
                run['steps'].append(dict(from_frame=j-1,to_frame=j,baseline_step_px=old_step,
                    candidate_step_px=new_step,correction_step_px=correction_step,torso_px=torso,failures=fail))
        run['failures']=sorted(set(run['failures']));run['accepted']=not run['failures']
        for j in range(start,end+1):
            audits[j]['run_decision']='accepted' if run['accepted'] else 'rejected'
            audits[j]['run_failures']=run['failures']
            if run['accepted']:
                out[j]['landmarks'][14][:2]=(np.array(audits[j]['candidate_xy'])/[width,height]).tolist()
        runs.append(run);i+=1
    for f,o,audit in zip(frames,out,audits):
        audit['applied']=f.get('landmarks')!=o.get('landmarks')
        o['offline_elbow_candidate']=audit
    return out,runs
