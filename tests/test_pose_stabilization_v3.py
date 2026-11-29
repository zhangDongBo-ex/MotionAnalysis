from copy import deepcopy
from backend.pose_stabilization import stabilize_slow_arm
from backend.pose_stabilization_v3 import stabilize_quiet_arm


def sample_frames():
    rows=[]
    for i in range(5):
        points=[[.5,.5,0,1] for _ in range(33)]
        for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.5),24:(.55,.5),14:(.6,.35),16:(.6,.25)}.items():
            points[j][:2]=xy
        rows.append({'t':i/30,'angle':90.,'quality':{'excluded':False},'landmarks':points})
    return rows


def test_marginal_motion_accepted_by_v2_is_not_stabilized_by_v3():
    source=sample_frames()
    source[2]['landmarks'][16][0]+=.007
    saved=deepcopy(source)
    v2=stabilize_slow_arm(source,1000,1000)
    v3=stabilize_quiet_arm(source,1000,1000)
    assert v2[2]['stabilization']['applied']
    assert not v3[2]['stabilization']['applied']
    assert v3[2]['stabilization']['reason']=='quieter_motion_gate'
    assert v3[2]['landmarks']==source[2]['landmarks']
    assert source==saved


def test_quiet_jitter_keeps_v2_improvement_and_missing_angles_stay_missing():
    source=sample_frames();source[2]['landmarks'][16][0]+=.004
    v2=stabilize_slow_arm(source,1000,1000);v3=stabilize_quiet_arm(source,1000,1000)
    assert v3[2]['stabilization']['applied']
    assert v3[2]['landmarks']==v2[2]['landmarks']==source[1]['landmarks']
    source[2]['angle']=None
    v3=stabilize_quiet_arm(source,1000,1000)
    assert all(not f['stabilization']['applied'] for f in v3)
    assert v3[2]['angle'] is None
