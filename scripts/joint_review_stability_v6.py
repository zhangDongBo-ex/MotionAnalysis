"""Offline presentation filter over causal V6; never backfill or move joints."""
from copy import deepcopy
from scripts.joint_availability_v6 import JOINT_MAP,RULES as BASE

RULES=dict(policy='joint-review-stability-v6.1',minimum_run_frames=BASE['recovery_frames'],
    minimum_run_seconds=BASE['recovery_seconds'],uses_future_context=True,
    scope='Offline review only; discard short available runs including truncated clip tail',
    coordinate_changes=False,measurement_approved=False)


def stable_review(frames):
    out=deepcopy(frames);removed=[]
    for j in JOINT_MAP:
        key=str(j);runs=[]
        for i,f in enumerate(frames):
            r=f['joint_availability_v6'][key]
            if r['review_available']:
                if runs and i==runs[-1][1]+1 and r['segment_id']==frames[i-1]['joint_availability_v6'][key]['segment_id']:runs[-1][1]=i
                else:runs.append([i,i])
        short=set()
        for a,b in runs:
            if b-a+1<RULES['minimum_run_frames'] or frames[b]['t']-frames[a]['t']<RULES['minimum_run_seconds']-1e-5:
                short.update(range(a,b+1));removed.append(dict(joint=j,start=a,end=b,reason='short_supported_run'))
        for i,f in enumerate(out):
            row=deepcopy(f['joint_availability_v6'][key])
            if i in short:
                row.update(review_available=False,state='uncertain',review_xy=None,segment_id=None)
                row['reasons'].append('short_supported_run')
            row['uses_future_context']=True
            f.setdefault('joint_review_v6_1',{})[key]=row
    return out,removed
