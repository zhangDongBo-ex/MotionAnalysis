from copy import deepcopy
import pytest
from backend.wrist_bridge import bridge_wrist_exits
from backend.metrics import measure


def sample():
    frames=[]
    for i in range(4):
        p=[[.5,.5,0,1] for _ in range(33)]
        for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.5),24:(.55,.5),
                     14:(.55,.4),15:(.7,.3),16:(.5+.03*i,.4)}.items():p[j][:2]=xy
        frames.append({'t':i/60,'landmarks':p,'refinement':{'weight':.8},
                       'wrist_refinement':{'applied':i==0,'reason':'continued_exchange' if i==0 else 'no_reciprocal_exchange'}})
    frames[1]['landmarks'][16][:2]=[.69,.31]
    frames[1]['wrist_refinement']['reason']='hands_too_close'
    return frames


def test_short_bridge_preserves_other_joints_and_excludes_measurements():
    f=sample();original=deepcopy(f);out=bridge_wrist_exits(f,1000,1000,'right')
    assert f==original
    assert out[1]['landmarks'][16][:2]==pytest.approx([.53,.4])
    for a,b in zip(f,out):
        assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=16)
        assert a['refinement']==b['refinement'] and a['wrist_refinement']==b['wrist_refinement']
    assert out[1]['wrist_bridge']['original_landmark']==f[1]['landmarks'][16]
    result=measure(out,{'width':1000,'height':1000,'fps':60},{'start':0,'end':.05,'anchor':1/60},'right')
    assert result['series'][1]['elbow'] is None and result['series'][1]['wrist_height'] is None
    assert result['series'][2]['elbow'] is not None
    assert result['anchor_elbow'] is None


@pytest.mark.parametrize('failure',['missing','confidence','long_span','time_gap','bad_geometry'])
def test_failed_bridge_keeps_coordinates_and_marks_uncertainty(failure):
    f=sample()
    if failure=='missing':f[2]['landmarks']=None
    if failure=='confidence':f[2]['landmarks'][16][3]=.2
    if failure=='long_span':
        for j in (2,3):f[j]['t']+=.1
    if failure=='time_gap':
        for j in (2,3):f[j]['t']+=.01
    if failure=='bad_geometry':f[2]['landmarks'][16][:2]=[1.5,1.5]
    out=bridge_wrist_exits(f,1000,1000,'right')
    assert not out[1]['wrist_bridge']['estimated']
    assert out[1]['wrist_bridge']['identity_uncertain']
    assert out[1]['landmarks']==f[1]['landmarks']


def test_no_bridge_without_prior_identity_repair():
    f=sample();f[0]['wrist_refinement']['applied']=False
    assert bridge_wrist_exits(f,1000,1000,'right')==f


def test_uses_actual_time_and_supports_left_wrist():
    f=sample();f[1]['t']=.01
    for row in f:
        for a,b in [(13,14),(15,16)]:row['landmarks'][a],row['landmarks'][b]=row['landmarks'][b],row['landmarks'][a]
    out=bridge_wrist_exits(f,1000,1000,'left')
    assert out[1]['landmarks'][15][:2]==pytest.approx([.518,.4])
    assert out[1]['wrist_bridge']['joint']==15
