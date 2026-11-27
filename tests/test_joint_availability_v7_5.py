from copy import deepcopy
import pytest
from tests.test_joint_availability_v7_4 import sample
from scripts.joint_availability_v7_5 import local_support,release_rear_shoulders


@pytest.mark.parametrize('failure',['missing','nan','low_peak','disagreement','out_of_frame'])
def test_local_pair_requires_valid_agreeing_same_image_observations(failure):
    args,_=sample();obs=deepcopy([v[0] for v in args[1][:2]])
    if failure=='missing':obs[0]['keypoints']=None
    if failure=='nan':obs[0]['keypoints'][5][0]=float('nan')
    if failure=='low_peak':obs[0]['scores'][5]=0
    if failure=='disagreement':obs[0]['keypoints'][5][0]+=100
    if failure=='out_of_frame':obs[0]['keypoints'][5][0]=-1
    assert not local_support(args[0][0],obs,1000,1000,300,11)[0]


def test_local_evidence_changes_only_the_requested_entry_route():
    args,ev=sample();local=deepcopy(args[1][:2])
    for row in ev:row['11']['checks']['spread_torso']=.02
    source=deepcopy(ev)
    entry,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'entry')
    exit_only,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'exit')
    assert entry[1]['11']['checks']['rear_release_confirmed']
    assert not exit_only[1]['11']['checks']['rear_release_confirmed']
    assert source==ev
    for a,b in zip(entry,ev):
        for key in ('13','14','15','16'):assert a[key]==b[key]


def test_local_exit_route_cannot_override_two_sided_risk_or_hard_failures():
    args,ev=sample();local=deepcopy(args[1][:2])
    ev[2]['11']['checks']['shoulder_depth_excess_torso']=[.1,.3]
    ev[3]['11']['checks']['shoulder_depth_excess_torso']=[.3,.3]
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'exit')
    assert result[2]['11']['checks']['local_exit_extension_used']
    assert not result[3]['11']['checks']['rear_release_confirmed']
    ev[2]['11']['reasons'].append('far_shoulder_hysteresis_risk')
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'exit')
    assert not result[2]['11']['evidence_supported']


@pytest.mark.parametrize('failure',['time','variant_count'])
def test_local_alignment_is_required(failure):
    args,ev=sample();local=deepcopy(args[1][:2])
    if failure=='time':local[0][0]['t']+=.1
    else:local.pop()
    with pytest.raises(ValueError):release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'entry')
