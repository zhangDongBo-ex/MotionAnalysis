from copy import deepcopy
import numpy as np
import pytest
from backend.wrist_observation import refine_observed_wrists
from backend.metrics import measure


def sample():
    p=[[.5,.5,0,1] for _ in range(33)]
    for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.5),24:(.55,.5),
                 13:(.6,.38),14:(.55,.4),15:(.72,.3),16:(.7,.3)}.items():p[j][:2]=xy
    frames=[{'t':i/60,'landmarks':deepcopy(p),'refinement':{'weight':.8},
             'wrist_refinement':{'applied':i==0,'reason':'hands_too_close' if i==1 else 'normal'}} for i in range(3)]
    xy=np.zeros((133,2));scores=np.ones(133)*3
    for a,b in [(5,11),(6,12),(7,13),(8,14)]:xy[a]=np.array(p[b][:2])*1000
    xy[9]=xy[91]=[700,300];xy[10]=xy[112]=[680,320]
    rows=[{'t':i/60,'keypoints':xy.tolist(),'scores':scores.tolist()} for i in range(3)]
    return frames,[deepcopy(rows) for _ in range(3)]


def test_coordinates_are_original_image_observations_not_average_or_interpolation():
    f,v=sample();original=deepcopy(f)
    for j in [9,10,91,112]:v[1][1]['keypoints'][j][0]+=3
    out=refine_observed_wrists(f,v,1000,1000)
    assert [i for i,x in enumerate(out) if x['wrist_observation']['applied']]==[1]
    assert out[1]['landmarks'][16][:2]==[.68,.32]
    assert out[1]['landmarks'][15][:2]==[.7,.3]
    assert f==original
    for a,b in zip(f,out):
        assert a['refinement']==b['refinement'] and a['wrist_refinement']==b['wrist_refinement']
        assert all(x==y for j,(x,y) in enumerate(zip(a['landmarks'],b['landmarks'])) if j not in (15,16))
        assert all(a['landmarks'][j][2]==b['landmarks'][j][2] for j in (15,16))
        assert 'wrist_bridge' not in b
    m=measure(out,{'width':1000,'height':1000,'fps':60},{'start':0,'end':2/60,'anchor':1/60},'right')
    assert m['series'][1]['elbow'] is None and m['series'][1]['wrist_height'] is None
    assert m['anchor_elbow'] is None


@pytest.mark.parametrize('failure',['missing','peak','collapse','root','transform','body','nan','baseline'])
def test_rejects_unreliable_current_image_candidates(failure):
    f,v=sample()
    if failure=='missing':v[0][1]['keypoints']=None
    if failure=='peak':v[1][1]['scores'][112]=.1
    if failure=='collapse':
        for variant in v:
            variant[1]['keypoints'][10]=variant[1]['keypoints'][112]=[700,300]
    if failure=='root':v[0][1]['keypoints'][112]=[900,400]
    if failure=='transform':
        for j in (10,112):v[2][1]['keypoints'][j][0]-=30
    if failure=='body':v[0][1]['keypoints'][6]=[900,900]
    if failure=='nan':v[0][1]['scores'][10]=float('nan')
    if failure=='baseline':f[1]['landmarks'][16][3]=.1
    out=refine_observed_wrists(f,v,1000,1000)
    assert not out[1]['wrist_observation']['applied']
    assert out[1]['landmarks']==f[1]['landmarks']


def test_does_not_use_an_unreliable_opposite_elbow_as_identity_anchor():
    f,v=sample();f[1]['landmarks'][13][3]=.4
    out=refine_observed_wrists(f,v,1000,1000)
    assert out[1]['wrist_observation']['applied']
    assert out[1]['wrist_observation']['evidence']['baseline_body_anchors']==[11,12,14]
    assert out[1]['landmarks'][13]==f[1]['landmarks'][13]


def test_good_candidate_without_exit_trigger_cannot_replace_existing_improvements():
    f,v=sample();f[0]['wrist_refinement']['applied']=False
    out=refine_observed_wrists(f,v,1000,1000)
    assert not any(x['wrist_observation']['applied'] for x in out)


def test_bad_alignment_and_schema_fail_loudly():
    f,v=sample();v[1][1]['t']+=.001
    with pytest.raises(ValueError,match='alignment'):refine_observed_wrists(f,v,1000,1000)
    f,v=sample();v[0][1]['keypoints']=v[0][1]['keypoints'][:17]
    with pytest.raises(ValueError,match='133'):refine_observed_wrists(f,v,1000,1000)
