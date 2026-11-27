from copy import deepcopy
import pytest
from scripts.joint_availability_v7_4 import release_rear_shoulders
from scripts.joint_availability_v7 import gate
from tests.test_joint_availability_v7_2 import inputs
from scripts.joint_availability_v7_3 import evidence_sequence


def sample(n=8,joint=11):
    args=inputs(n)
    for series in (args[0],args[3]):
        for f in series:f['landmarks'][joint][2]=.1;f['landmarks'][0][2]=.3
    ev,_=evidence_sequence(*args,1000,1000,1000)
    assert all(r[str(joint)]['reasons']==['rear_view_far_shoulder_risk'] for r in ev)
    return args,ev


@pytest.mark.parametrize('j',[11,12])
def test_release_requires_two_seeds_and_never_backfills(j):
    args,ev=sample(joint=j);old=deepcopy(ev)
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000)
    rows,_,_=gate(result,[f['t'] for f in args[0]])
    assert not rows[0][str(j)]['review_available'] and rows[1][str(j)]['review_available']
    assert ev==old
    for a,b in zip(ev,result):
        for key in ('13','14','15','16'):assert a[key]==b[key]


@pytest.mark.parametrize('failure',['depth','hard_image','gap','weak_image','missing_context'])
def test_active_release_exits_on_risk_without_delaying_boundary(failure):
    args,ev=sample();r=ev[3]['11']
    if failure=='depth':r['checks']['shoulder_depth_excess_torso']=[0,.21]
    if failure=='hard_image':r['reasons'].append('head_overlap_risk')
    if failure=='weak_image':r['checks']['min_peak']=0
    if failure=='missing_context':args[3][3]['landmarks'][11][3]=0
    if failure=='gap':
        for f in args[0][3:]:f['t']+=.2
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000)
    rows,_,_=gate(result,[f['t'] for f in args[0]])
    assert rows[2]['11']['review_available'] and not rows[3]['11']['review_available']


def test_relaxed_hold_cannot_seed_release_or_bridge_broken_confirmation():
    args,ev=sample()
    ev[1]['11']['checks']['spread_torso']=.02
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000)
    rows,_,_=gate(result,[f['t'] for f in args[0]])
    assert not any(r['11']['review_available'] for r in rows[:3])
    assert rows[3]['11']['review_available']


def test_other_shoulder_risk_is_never_overridden():
    args,ev=sample()
    for r in ev:r['11']['reasons'].append('far_shoulder_hysteresis_risk')
    result,_=release_rear_shoulders(ev,args[0],args[3],1000,1000,1000)
    assert all(not r['11']['evidence_supported'] for r in result)
