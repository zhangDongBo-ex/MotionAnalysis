from copy import deepcopy
import numpy as np
import pytest
from tests.test_joint_availability_v6 import sample
from scripts.joint_availability_v7 import frame_evidence_v7,annotate,gate
from scripts.joint_availability_v6 import JOINT_MAP


def evidence(f=None,v=None,q=None,b=None):
    if f is None:f,v,q=sample()
    return frame_evidence_v7(f,v,q,deepcopy(f) if b is None else b,1000,1000,1000)


def test_far_shoulder_is_depth_based_not_anatomical_left():
    for far in (11,12):
        f,v,q=sample();f['landmarks'][far][2]=.3
        e=evidence(f,v,q)
        assert 'far_shoulder_self_occlusion_risk' in e[str(far)]['reasons']
        assert e[str(23-far)]['evidence_supported']


def test_frontal_and_disagreeing_depth_are_not_confused():
    assert evidence()['11']['evidence_supported'] and evidence()['12']['evidence_supported']
    f,v,q=sample();f['landmarks'][11][2]=.3;b=deepcopy(f);b['landmarks'][11][2]=-.3
    e=evidence(f,v,q,b)
    assert all('shoulder_depth_order_ambiguous' in e[str(j)]['reasons'] for j in (11,12))


def test_expanded_torso_band_needs_consistent_behind_depth():
    f,v,q=sample();f['landmarks'][14][:2]=[.64,.45]
    for o in v:o['keypoints'][8]=[640,450]
    f['landmarks'][14][2]=.2
    assert 'torso_depth_overlap_risk' in evidence(f,v,q)['14']['reasons']
    b=deepcopy(f);b['landmarks'][14][2]=-.2
    assert 'torso_depth_overlap_risk' not in evidence(f,v,q,b)['14']['reasons']


def test_head_projection_exception_requires_two_foreground_estimates():
    f,v,q=sample();f['landmarks'][14][:2]=[.5,.15];f['landmarks'][14][2]=-.2
    for o in v:o['keypoints'][8]=[500,150]
    assert 'head_overlap_risk' not in evidence(f,v,q)['14']['reasons']
    b=deepcopy(f);b['landmarks'][14][2]=.2
    assert 'head_overlap_risk' in evidence(f,v,q,b)['14']['reasons']


def test_low_confidence_can_use_strong_exterior_evidence_without_score_promotion():
    f,v,q=sample();f['landmarks'][14][3]=.55
    e=evidence(f,v,q)
    assert e['14']['evidence_supported'] and e['14']['strong_exterior_evidence']
    assert f['landmarks'][14][3]==.55
    v[0]['scores'][8]=3
    assert 'low_joint_confidence' in evidence(f,v,q)['14']['reasons']


def test_rapid_recovery_is_not_enabled_by_confidence_alone():
    e=evidence();rows,events,_=gate([deepcopy(e) for _ in range(7)],np.arange(7)/60)
    assert not rows[0]['14']['review_available'] and rows[1]['14']['review_available']
    assert not rows[1]['11']['review_available'] and rows[3]['11']['review_available']
    e['14']['strong_exterior_evidence']=False
    rows,_,_=gate([deepcopy(e) for _ in range(7)],np.arange(7)/60)
    assert not rows[2]['14']['review_available'] and rows[3]['14']['review_available']


def test_short_strong_observation_retained_weak_singleton_removed():
    e=evidence();seq=[deepcopy(e) for _ in range(6)]
    for x in seq[2:]:x['14'].update(evidence_supported=False,reasons=['torso_overlap_risk'])
    rows,_,_=gate(seq,np.arange(6)/60)
    assert rows[1]['14']['review_available'] and not rows[2]['14']['review_available']
    for i,x in enumerate(seq):x['14'].update(evidence_supported=i<4,reasons=[] if i<4 else ['torso_overlap_risk'],strong_exterior_evidence=False)
    rows,_,removed=gate(seq,np.arange(6)/60)
    assert not any(x['14']['review_available'] for x in rows)
    assert any(r['joint']==14 for r in removed)


def test_masks_do_not_move_points_and_no_filling_gaps():
    f,v,q=sample();ff=[dict(deepcopy(f),t=i/60) for i in range(10)];back=deepcopy(ff)
    qq=[deepcopy(q) for _ in ff];qq[4]['saturated_fraction']=.9
    out,_=annotate(ff,[[deepcopy(o) for _ in ff] for o in v],qq,back,1000,1000,1000)
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(out,ff))
    assert not out[4]['joint_availability_v7']['14']['review_available']
    assert out[3]['joint_availability_v7']['14']['segment_id']!=out[6]['joint_availability_v7']['14']['segment_id']
    assert all(not r['measurement_approved'] for x in out for r in x['joint_availability_v7'].values())
    back[0]['t']=.1
    with pytest.raises(ValueError):annotate(ff,[[o]*10 for o in v],qq,back,1000,1000,1000)
