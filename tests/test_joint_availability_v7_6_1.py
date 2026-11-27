from copy import deepcopy
import pytest
from scripts.joint_availability_v7_6_1 import refine,ADJUSTMENT


def rows(shown,adjusted):
    frames=[]
    for i in range(len(shown)):
        records={str(j):dict(review_available=False,evidence_supported=False,state='uncertain',segment_id=None,measurement_approved=False,uses_future_context=True,
            reasons=['hidden'],evidence_adjustments=[],strong_exterior_evidence=False,review_xy=None,display_suppressed=False) for j in range(11,17)}
        records['14'].update(review_available=shown[i],evidence_supported=shown[i],state='supported' if shown[i] else 'uncertain',segment_id=0 if shown[i] else None,
            reasons=[] if shown[i] else ['hidden'],evidence_adjustments=[ADJUSTMENT] if i in adjusted else [])
        frames.append(dict(t=i*.02,landmarks=[[0.,0.,0.,1.]]*33,joint_review_v7_6=records))
    return frames


def mask(fs):return [f['joint_review_v7_6_1']['14']['review_available'] for f in fs]


def test_early_confirmation_without_current_evidence_is_rejected():
    a=rows([False]*6,[]);b=rows([True]*6,[0,1]);f,audit=refine(a,b)
    assert mask(f)==[False]*6
    assert len(audit['rejected_without_current_frame_evidence'])==4


def test_sustained_evidence_can_start_new_run_without_filling_hidden_gap():
    a=rows([True]*4+[False]*8,[]);b=rows([True]*4+[False]*3+[True]*5,list(range(7,12)))
    before=deepcopy(a);f,_=refine(a,b)
    assert mask(f)==[True]*4+[False]*3+[True]*5 and a==before
    assert f[0]['joint_review_v7_6_1']['14']['segment_id']!=f[7]['joint_review_v7_6_1']['14']['segment_id']
    for x,y in zip(a,f):
        for j in ['11','12','13','15','16']:assert x['joint_review_v7_6'][j]==y['joint_review_v7_6_1'][j]


def test_single_frame_evidence_flicker_is_not_promoted():
    a=rows([False]*5,[]);b=rows([False,False,True,False,False],[2]);f,_=refine(a,b)
    assert not any(mask(f))


def test_current_failure_overrides_foreground_adjustment():
    a=rows([False]*5,[]);b=rows([True]*5,list(range(5)))
    for f in b:f['joint_review_v7_6']['14']['reasons']=['existing_quality_excluded']
    f,_=refine(a,b);assert not any(mask(f))


def test_time_gap_splits_run_and_prevents_combined_duration_credit():
    a=rows([False]*4,[]);b=rows([True]*4,list(range(4)))
    for fs in [a,b]:
        fs[2]['t']=.2;fs[3]['t']=.22
    f,_=refine(a,b);assert not any(mask(f))


def test_proposal_cannot_change_coordinates_or_time():
    a=rows([False]*4,[]);b=rows([True]*4,list(range(4)));b[1]['t']=.021
    with pytest.raises(ValueError,match='match guard'):refine(a,b)


def test_existing_guard_visibility_is_never_removed():
    a=rows([True]*5,[]);b=rows([False]*5,[]);f,_=refine(a,b)
    assert all(mask(f))
