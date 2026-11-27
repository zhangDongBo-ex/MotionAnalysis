"""Keep V7.6 guard; admit only directly supported foreground elbow recovery.

Offline display policy, not calibrated physical visibility. No labels/clip IDs.
"""
from copy import deepcopy
import math
from scripts.joint_review_stability_v7_1 import stable_review,RULES as STABILITY

ADJUSTMENT='torso_projection_cleared_by_five_view_and_bidirectional_foreground_evidence'
RULES=dict(policy='joint-availability-v7.6.1-direct-foreground',coordinate_updates=False,measurement_approved=False,uses_future_context=True,
    admission='V7.6 foreground proposal must already pass recovery gate AND contain current-frame foreground clearance, without failure reasons.',
    preserve='All guard-visible points, every non-elbow record, and all historical fields.',
    filtering='Inherited minimum shown duration; no interpolation, temporal gap filling, or backdating.',
    scope='Seen-video/seen-label development; allow sustained evidence-based recovery, report new display runs separately from short flashes.')


def refine(guard,foreground):
    if len(guard)!=len(foreground):raise ValueError('Aligned frame counts required')
    times=[f['t'] for f in guard]
    if not all(math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):raise ValueError('Increasing finite times required')
    for a,b in zip(guard,foreground):
        if a['t']!=b['t'] or a['landmarks']!=b['landmarks']:raise ValueError('Proposal coordinates and times must match guard')
    out=deepcopy(guard);admitted=[];rejected=[];changed_joints=set()
    for i,(a,b,f) in enumerate(zip(guard,foreground,out)):
        row=deepcopy(a['joint_review_v7_6'])
        for j in ('13','14'):
            baseline=a['joint_review_v7_6'][j];proposal=b['joint_review_v7_6'][j]
            if baseline['review_available'] or not proposal['review_available']:continue
            direct=ADJUSTMENT in proposal['evidence_adjustments'] and proposal['evidence_supported'] and not proposal['reasons']
            if direct:
                row[j]=deepcopy(proposal);row[j]['foreground_current_frame_required']=True
                admitted.append(dict(index=i,joint=int(j)));changed_joints.add(j)
            else:rejected.append(dict(index=i,joint=int(j),reason='no_current_frame_foreground_clearance'))
        f['joint_review_v7_6_1']=row
    # Rebuild segment identities only for changed joints. A source time gap always splits a run.
    for j in changed_joints:
        segment=-1;active=False
        for i,f in enumerate(out):
            r=f['joint_review_v7_6_1'][j];shown=r['review_available'];gap=i>0 and times[i]-times[i-1]>STABILITY['max_gap_seconds']+1e-5
            if shown and (not active or gap):segment+=1
            r['segment_id']=segment if shown else None;active=shown
    adapter=deepcopy(out)
    for f in adapter:f['joint_availability_v7']=deepcopy(f['joint_review_v7_6_1'])
    filtered,removed=stable_review(adapter)
    for original,f,ff in zip(guard,out,filtered):
        for j in changed_joints:
            f['joint_review_v7_6_1'][j]=deepcopy(ff['joint_review_v7_1'][j])
            if original['joint_review_v7_6'][j]['review_available'] and not f['joint_review_v7_6_1'][j]['review_available']:
                raise AssertionError('Must not suppress previously shown guard points')
    return out,dict(admitted_by_current_frame_evidence=admitted,rejected_without_current_frame_evidence=rejected,short_runs_removed=removed)
