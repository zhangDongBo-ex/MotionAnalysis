from copy import deepcopy
import numpy as np
import pytest
from tests.test_joint_availability_v7_2 import inputs,elbow
from scripts.joint_availability_v7_3 import evidence_sequence,annotate,exterior_distance
from scripts.joint_review_stability_v7_1 import available_runs,is_short


@pytest.mark.parametrize('far',[11,12])
def test_rear_view_far_shoulder_is_blocked_even_with_wide_projection(far):
    args=inputs(3)
    for series in (args[0],args[3]):
        for f in series:f['landmarks'][far][2]=.1;f['landmarks'][0][2]=.3
    rows,_=evidence_sequence(*args,1000,1000,1000)
    assert all('rear_view_far_shoulder_risk' in r[str(far)]['reasons'] for r in rows)
    assert all(r[str(23-far)]['evidence_supported'] for r in rows)


def test_rear_guard_needs_positive_clearance_not_missing_face_evidence():
    args=inputs(3)
    for series in (args[0],args[3]):
        for f in series:f['landmarks'][11][2]=.1;f['landmarks'][0][2]=.3
        series[1]['landmarks'][0][3]=.1
        series[2]['landmarks'][0][2]=-.3
    rows,_=evidence_sequence(*args,1000,1000,1000)
    assert rows[1]['11']['checks']['rear_shoulder_risk_latched']
    assert not rows[2]['11']['checks']['rear_shoulder_risk_latched']
    assert rows[2]['11']['evidence_supported']


def adaptive_inputs(n=10):
    args=inputs(n);elbow(args,0)
    for i in range(1,n):elbow(args,i,x=.66,z=0)
    return args


def test_adaptive_clearance_requires_consecutive_evidence_and_recovery_confirmation():
    args=adaptive_inputs();original=deepcopy(args)
    rows,_=evidence_sequence(*args,1000,1000,1000)
    assert rows[1]['14']['checks']['elbow_risk_latched']
    assert rows[2]['14']['checks']['adaptive_clearance_confirmed']
    result,_=annotate(*args,1000,1000,1000)
    assert not result[2]['joint_review_v7_3']['14']['review_available']
    assert result[3]['joint_review_v7_3']['14']['review_available']
    assert args==original and all(a['landmarks']==b['landmarks'] for a,b in zip(args[0],result))
    for j in range(11,17):assert all(not is_short(result,a,b) for a,b in available_runs(result,'joint_review_v7_3',j))


@pytest.mark.parametrize('failure',['weak_image','time_gap','reverse_disagreement'])
def test_adaptive_confirmation_does_not_bridge_a_failure(failure):
    args=adaptive_inputs()
    if failure=='weak_image':args[1][0][2]['scores'][8]=1
    elif failure=='reverse_disagreement':args[3][2]['landmarks'][14][0]=.9
    else:
        for series in [args[0],args[3]]+args[1]:
            for f in series[2:]:f['t']+=.2
    rows,_=evidence_sequence(*args,1000,1000,1000)
    assert rows[2]['14']['checks']['elbow_risk_latched']
    assert not rows[2]['14']['checks']['adaptive_clearance_confirmed']


def test_polygon_distance_is_winding_independent_and_rejects_bad_geometry():
    polygon=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    assert exterior_distance(np.array([1.2,.5]),polygon,1)==pytest.approx(.2)
    assert exterior_distance(np.array([1.2,.5]),polygon[::-1],1)==pytest.approx(.2)
    assert exterior_distance(np.array([.5,.5]),polygon,1)<0
    assert exterior_distance(np.array([1,.5]),np.zeros((4,2)),1) is None


def test_ambiguous_depth_or_core_overlap_is_never_waived():
    args=adaptive_inputs(3)
    elbow(args,1,x=.5,z=0)
    args[3][2]['landmarks'][14][2]=.2
    rows,_=evidence_sequence(*args,1000,1000,1000)
    assert not rows[1]['14']['evidence_supported']
    assert not rows[2]['14']['checks']['adaptive_clearance_supported']
