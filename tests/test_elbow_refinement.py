from copy import deepcopy
import numpy as np
import pytest
from backend.refinement import refine_elbows, BURST_RULES


def sample(hand='right'):
    elbow = 14 if hand == 'right' else 13
    frames = []
    for i in range(3):
        p = [[.5,.5,0,1] for _ in range(33)]
        for j,xy in {11:(.48,.3),12:(.5,.3),23:(.48,.5),24:(.5,.5),
                     elbow:(.54+.01*i,.4),elbow+2:(.7,.45)}.items():
            p[j][:2] = xy
        frames.append({'t':i/60, 'landmarks':p})
    back = deepcopy(frames)
    for f in back: f['landmarks'][elbow][0] += .02
    return frames,back,elbow


@pytest.mark.parametrize('hand',['right','left'])
def test_refines_only_elbow_xy_and_keeps_all_other_points_exact(hand):
    f,b,e = sample(hand); original = deepcopy(f)
    b[1]['landmarks'][e][2:] = [99,.8]
    out = refine_elbows(f,b,1000,1000,hand)
    assert out[1]['refinement']['applied']
    assert out[1]['landmarks'][e] == [round((b[1]['landmarks'][e][0]+f[1]['landmarks'][e][0])/2,5),.4,0,.8]
    assert out[1]['refinement']['weight'] == .5
    assert all(out[1]['landmarks'][j] == f[1]['landmarks'][j] for j in range(33) if j!=e)
    assert f == original
    assert not out[0]['refinement']['applied'] and not out[2]['refinement']['applied']


@pytest.mark.parametrize('case',['missing','confidence','quality','time_gap','opposite','stationary','too_far','segment'])
def test_unreliable_or_inconsistent_corrections_keep_forward_pose(case):
    f,b,e = sample()
    if case=='missing': b[1]['landmarks'] = None
    elif case=='confidence': b[1]['landmarks'][e][3] = .59
    elif case=='quality': f[1]['quality'] = {'excluded':True}
    elif case=='time_gap': f[2]['t']=b[2]['t']=.5
    elif case=='opposite': b[1]['landmarks'][e][0]=.53
    elif case=='stationary':
        for row in f: row['landmarks'][e][0]=.55
    elif case=='too_far': b[1]['landmarks'][e][0]=.9
    elif case=='segment':
        for i,row in enumerate(f): row['landmarks'][e][:2]=[.5+.01*i,.32]
        b[1]['landmarks'][e][:2]=[.53,.32]
    out=refine_elbows(f,b,1000,1000,'right')
    assert not out[1]['refinement']['applied']
    assert out[1]['landmarks']==f[1]['landmarks']


def test_alignment_is_exact_and_missing_forward_is_never_filled():
    f,b,_=sample()
    f[1]['landmarks']=None
    out=refine_elbows(f,b,1000,1000,'right')
    assert out[1]['landmarks'] is None
    b[1]['t']+=.001
    with pytest.raises(ValueError,match='alignment'):
        refine_elbows(f,b,1000,1000,'right')


def test_correction_ramps_at_run_edges_and_reaches_full_weight_inside():
    f,b,e=sample()
    template=deepcopy(f[1]);frames=[]
    for i in range(7):
        row=deepcopy(template);row['t']=i/60;row['landmarks'][e][0]=.53+.01*i
        frames.append(row)
    back=deepcopy(frames)
    for row in back: row['landmarks'][e][0]+=.02
    out=refine_elbows(frames,back,1000,1000,'right')
    assert [row['refinement'].get('weight',0) for row in out]==[0,.5,1,1,1,.5,0]
    assert all(out[i]['landmarks'][16]==frames[i]['landmarks'][16] for i in range(7))


def burst_sample(fps=60, hand='right'):
    template, _, elbow = sample(hand)
    frames=[]
    for i in range(round(fps*2/15)+1):
        row=deepcopy(template[0]);row['t']=i/fps
        row['landmarks'][elbow][:2]=[.52+1.2*row['t'],.4]
        row['landmarks'][elbow+2][:2]=[.85,.45]
        frames.append(row)
    back=deepcopy(frames)
    for row in back:
        row['landmarks'][elbow][0]+=.02
        row['landmarks'][elbow][2:]=[99,.8]
    return frames,back,elbow


@pytest.mark.parametrize('fps',[30,60,120])
@pytest.mark.parametrize('hand',['left','right'])
def test_burst_v2_preserves_other_joints_and_bounds_every_step(fps,hand):
    f,b,e=burst_sample(fps,hand);original=deepcopy(f)
    out=refine_elbows(f,b,1000,1000,hand,policy='burst-v2')
    assert any(r['refinement']['applied'] for r in out)
    assert f==original
    for before,after in zip(f,out):
        assert all(before['landmarks'][j]==after['landmarks'][j] for j in range(33) if j!=e)
        assert before['landmarks'][e][2]==after['landmarks'][e][2]
        if after['refinement']['applied']:
            assert after['landmarks'][e][3]==.8
            assert 0<after['refinement']['weight']<=1
    a=np.array([r['landmarks'][e][:2] for r in f])*1000
    c=np.array([r['landmarks'][e][:2] for r in out])*1000
    delta=np.diff(c-a,axis=0);step=np.diff(a,axis=0)
    assert np.all(np.linalg.norm(delta,axis=1)<=BURST_RULES['max_correction_step_fraction']*np.linalg.norm(step,axis=1)+1e-9)
    assert out[0]['landmarks']==f[0]['landmarks'] and out[-1]['landmarks']==f[-1]['landmarks']


def test_burst_v2_rejects_slow_runs_and_restores_original_confidence():
    f,b,e=sample();b[1]['landmarks'][e][3]=.7
    assert refine_elbows(f,b,1000,1000,'right')[1]['refinement']['applied']
    out=refine_elbows(f,b,1000,1000,'right',policy='burst-v2')
    assert all(a['landmarks']==z['landmarks'] for a,z in zip(f,out))
    assert out[1]['refinement']['reason']=='insufficient_burst_support'


def test_burst_v2_requires_sustained_support_not_an_isolated_speed_peak():
    f,b,e=burst_sample()
    for row,x in zip(f,[.52,.53,.54,.57,.58,.59,.60,.61,.62]):
        row['landmarks'][e][0]=x
    b=deepcopy(f)
    for row in b:row['landmarks'][e][0]+=.02
    out=refine_elbows(f,b,1000,1000,'right',policy='burst-v2')
    assert max(r['refinement'].get('speed',0) for r in out)>=6
    assert not any(r['refinement']['applied'] for r in out)


def test_burst_v2_does_not_invent_motion_at_stationary_boundary():
    f,b,e=burst_sample();f[0]['landmarks'][e][:2]=f[1]['landmarks'][e][:2].copy()
    out=refine_elbows(f,b,1000,1000,'right',policy='burst-v2')
    assert all(a['landmarks']==z['landmarks'] for a,z in zip(f,out))
    assert any(r['refinement']['reason']=='stationary_boundary' for r in out)


def test_invalid_refinement_policy_is_not_silently_accepted():
    f,b,_=sample()
    with pytest.raises(ValueError,match='policy'):
        refine_elbows(f,b,1000,1000,'right',policy='typo')
    with pytest.raises(ValueError,match='policy'):
        refine_elbows(f,b,1000,1000,'right',False,policy='burst-v2')
