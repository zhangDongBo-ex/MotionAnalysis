from copy import deepcopy
from tests.test_joint_availability_v7_4 import sample
from scripts.joint_availability_v7_5_1 import release_rear_shoulders


def run(ev,args,local):return release_rear_shoulders(ev,args[0],args[3],1000,1000,1000,local,'entry')[0]


def test_new_evidence_cannot_be_dropped_immediately_after_release():
    args,ev=sample();local=deepcopy(args[1][:2])
    for r in ev:r['11']['checks']['spread_torso']=.02
    local[0][2]['scores'][5]=0
    out=run(ev,args,local)
    assert out[1]['11']['checks']['rear_release_confirmed']
    assert not out[2]['11']['checks']['rear_release_confirmed']
    assert out[2]['11']['checks']['local_continuation_failed']
    assert not out[3]['11']['checks']['rear_release_confirmed']
    assert out[4]['11']['checks']['rear_release_confirmed']


def test_only_two_consecutive_original_strict_seeds_end_dependency():
    args,ev=sample();local=deepcopy(args[1][:2])
    for i in (0,1):ev[i]['11']['checks']['spread_torso']=.02
    for i in range(4,8):local[0][i]['scores'][5]=0
    out=run(ev,args,local)
    assert out[2]['11']['checks']['local_continuation_required']
    assert out[3]['11']['checks']['original_strict_seed_confirmed']
    assert not out[3]['11']['checks']['local_continuation_required']
    assert out[4]['11']['checks']['rear_release_confirmed']


def test_new_entry_does_not_extend_depth_exit():
    args,ev=sample();local=deepcopy(args[1][:2])
    ev[3]['11']['checks']['shoulder_depth_excess_torso']=[.1,.3]
    out=run(ev,args,local)
    assert out[2]['11']['checks']['rear_release_confirmed']
    assert not out[3]['11']['checks']['rear_release_confirmed']
