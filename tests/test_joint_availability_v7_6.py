from copy import deepcopy
import numpy as np
import pytest
from scripts.joint_availability_v7_6 import adjust_frame,image_support,annotate


def sample():
    p=np.zeros((33,4));p[:,3]=.95
    for j,xy in {11:(.4,.3),12:(.6,.3),23:(.4,.6),24:(.6,.6),13:(.75,.45),15:(.75,.42),14:(.2,.45),16:(.2,.2)}.items():p[j,:2]=xy
    p[13,2]=.4;p[15,2]=-.2
    frame=dict(t=0.,landmarks=p.tolist());reverse=deepcopy(frame)
    points=np.zeros((133,2))
    for j,k in {11:5,12:6,13:7,14:8,15:9,16:10}.items():points[k]=p[j,:2]*1000
    observations=[dict(keypoints=points.tolist(),scores=[5.]*133) for _ in range(5)]
    ev={str(j):dict(reasons=[],checks=dict(depth_behind_front_torso=[.4,.4]),evidence_supported=True,strong_exterior_evidence=True,evidence_adjustments=[]) for j in range(11,17)}
    return ev,frame,reverse,observations


def run(args,mode='guard'):return adjust_frame(*args,1000,1000,1000,mode)


def test_short_projected_forearm_with_consistent_depth_hides_without_moving_points():
    args=sample();before=deepcopy(args);r=run(args)
    assert not r['13']['evidence_supported']
    assert r['13']['reasons']==['foreshortened_forearm_depth_overlap_risk']
    assert args==before
    for j in ['11','12','15','16']:assert r[j]==args[0][j]


@pytest.mark.parametrize('failure',['foreground_elbow','reverse_depth_conflict','one_long_image_forearm','missing_image','low_wrist_confidence','nonfinite_image'])
def test_close_wrist_alone_does_not_establish_occlusion(failure):
    ev,f,b,obs=sample()
    if failure=='foreground_elbow':ev['13']['checks']['depth_behind_front_torso']=[-.4,-.4]
    elif failure=='reverse_depth_conflict':b['landmarks'][13][2]=-.4
    elif failure=='one_long_image_forearm':obs[4]['keypoints'][9]=[750,100]
    elif failure=='missing_image':obs[4]['keypoints']=None
    elif failure=='low_wrist_confidence':f['landmarks'][15][3]=.1
    elif failure=='nonfinite_image':obs[4]['keypoints'][9][0]=float('nan')
    r=run((ev,f,b,obs))
    assert r['13']['evidence_supported']
    assert not r['13']['checks']['foreshortened_forearm_risk']


def test_foreground_clearance_does_not_bypass_unrelated_quality_failure():
    args=sample();args[0]['13'].update(reasons=['torso_core_overlap_risk','existing_quality_excluded'],evidence_supported=False)
    args[0]['13']['checks']['depth_behind_front_torso']=[-.5,-.5]
    r=run(args,'foreground')
    assert not r['13']['evidence_supported'] and 'existing_quality_excluded' in r['13']['reasons']


def test_supported_foreground_clearance_keeps_ordinary_recovery_confirmation():
    args=sample();args[0]['13'].update(reasons=['torso_core_overlap_risk'],evidence_supported=False)
    args[0]['13']['checks']['depth_behind_front_torso']=[-.5,-.5]
    r=run(args,'foreground')['13']
    assert r['evidence_supported'] and not r['strong_exterior_evidence']


def test_nonfinite_or_out_of_frame_image_cannot_release_hidden_point():
    args=sample();args[3][0]['keypoints'][7]=[-1,400]
    assert image_support(args[1],args[3],1000,1000,300,13)[0] is False


def test_local_timestamps_must_match_before_inference():
    with pytest.raises(ValueError,match='Aligned local'):
        annotate([dict(t=0)],[],[],[],1000,1000,1000,[[dict(t=.1)],[dict(t=0)]],'guard')
