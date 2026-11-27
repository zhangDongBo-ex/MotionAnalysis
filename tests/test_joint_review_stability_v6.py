from copy import deepcopy
from scripts.joint_availability_v6 import JOINT_MAP
from scripts.joint_review_stability_v6 import stable_review


def frames(mask):
    return [dict(t=i/60,landmarks=[[i,j,.3,.9] for j in range(33)],joint_availability_v6={
        str(j):dict(review_available=m,state='supported' if m else 'uncertain',review_xy=[i,j] if m else None,
            segment_id=0 if i<5 else 1,reasons=[],measurement_approved=False) for j in JOINT_MAP}) for i,m in enumerate(mask)]


def test_isolated_and_tail_runs_removed_without_coordinate_changes():
    f=frames([True,False,False,False,False,True,True]);saved=deepcopy(f)
    out,removed=stable_review(f)
    assert f==saved and len(removed)==12
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(out,f))
    assert all(not r['review_available'] and r['review_xy'] is None for x in out for r in x['joint_review_v6_1'].values())


def test_four_60fps_frames_kept_and_causal_record_preserved():
    f=frames([True]*4+[False]*2);out,_=stable_review(f)
    assert all(x['joint_review_v6_1']['14']['review_available'] for x in out[:4])
    assert all(x['joint_review_v6_1']['14']['uses_future_context'] for x in out)
    assert all(a['joint_availability_v6']==b['joint_availability_v6'] for a,b in zip(f,out))


def test_never_joins_distinct_segments_or_fills_gap():
    f=frames([True]*10)
    for x in f[4:6]:x['joint_availability_v6']['14']['review_available']=False
    out,_=stable_review(f)
    assert not any(x['joint_review_v6_1']['14']['review_available'] for x in out[4:6])
    assert out[3]['joint_review_v6_1']['14']['segment_id']!=out[6]['joint_review_v6_1']['14']['segment_id']


def test_short_run_check_is_per_joint():
    f=frames([True]*4)
    for x in f[1:]:x['joint_availability_v6']['16']['review_available']=False
    out,_=stable_review(f)
    assert not out[0]['joint_review_v6_1']['16']['review_available']
    assert all(x['joint_review_v6_1']['14']['review_available'] for x in out)
