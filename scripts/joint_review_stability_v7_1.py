"""Offline display debounce over frozen V7 evidence; no gap filling or movement."""
from copy import deepcopy
import math
from scripts.joint_availability_v7 import RULES as V7
from scripts.joint_availability_v6 import JOINT_MAP

RULES=dict(policy='joint-review-stability-v7.1',minimum_run_frames=V7['minimum_run_frames'],
    minimum_run_seconds=V7['minimum_run_seconds'],max_gap_seconds=V7['max_gap_seconds'],
    strong_short_run_exception=False,uses_future_context=True,coordinate_updates=False,
    measurement_approved=False,scope='Offline playback only; retain V7 evidence separately for inspection.',
    suppression_semantics='Insufficient continuous display duration, not a physical occlusion label.',
    gap_policy='Never bridge hidden frames, source time gaps, or segment changes; no backfill or delayed exit.')


def available_runs(frames,field,joint):
    key=str(joint);runs=[]
    for i,f in enumerate(frames):
        r=f[field][key]
        if not r['review_available']:continue
        contiguous=(runs and runs[-1][1]==i-1 and r['segment_id']==frames[i-1][field][key]['segment_id']
            and f['t']-frames[i-1]['t']<=RULES['max_gap_seconds']+1e-5)
        if contiguous:runs[-1][1]=i
        else:runs.append([i,i])
    return runs


def is_short(frames,a,b):
    return b-a+1<RULES['minimum_run_frames'] or frames[b]['t']-frames[a]['t']<RULES['minimum_run_seconds']-1e-5


def stable_review(frames):
    times=[f['t'] for f in frames]
    if not all(math.isfinite(t) for t in times) or any(b<=a for a,b in zip(times,times[1:])):
        raise ValueError('Finite, strictly increasing timestamps required')
    out=deepcopy(frames);removed=[]
    for j in JOINT_MAP:
        key=str(j);short=set()
        for a,b in available_runs(frames,'joint_availability_v7',j):
            if is_short(frames,a,b):
                short.update(range(a,b+1))
                removed.append(dict(joint=j,start=a,end=b,frame_count=b-a+1,span_seconds=frames[b]['t']-frames[a]['t'],
                    all_strong_evidence=all(f['joint_availability_v7'][key]['strong_exterior_evidence'] for f in frames[a:b+1]),
                    reason='short_display_run'))
        for i,f in enumerate(out):
            row=deepcopy(f['joint_availability_v7'][key])
            row.update(display_suppressed=i in short,uses_future_context=True,measurement_approved=False)
            if i in short:
                row.update(review_available=False,state='display_suppressed',review_xy=None,segment_id=None)
                row['reasons'].append('short_display_run')
            f.setdefault('joint_review_v7_1',{})[key]=row
    return out,removed
