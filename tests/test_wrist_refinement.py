from copy import deepcopy
import pytest
from backend.wrist_refinement import refine_wrist_identity


def samples():
    rows=[]
    for i in range(5):
        p=[[.5,.5,0,1] for _ in range(33)]
        for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.5),24:(.55,.5),
                     15:(.3+.01*i,.3),16:(.6+.01*i,.5)}.items():p[j][:2]=xy
        p[15][2:]=[.1,.9];p[16][2:]=[.2,.95]
        if i in (2,3):p[15][:2],p[16][:2]=p[16][:2],p[15][:2]
        rows.append({'t':i/60,'landmarks':p,'refinement':{'applied':True,'weight':.8}})
    return rows


@pytest.mark.parametrize('mirror',[False,True])
def test_reciprocal_exchange_repairs_both_xy_and_preserves_elbow(mirror):
    f=samples()
    if mirror:
        for row in f:
            for p in row['landmarks']:p[0]=1-p[0]
    old=deepcopy(f);out=refine_wrist_identity(f,1000,1000)
    assert [i for i,r in enumerate(out) if r['wrist_refinement']['applied']]==[2,3]
    assert f==old
    for i,(a,b) in enumerate(zip(f,out)):
        assert a['refinement']==b['refinement']
        assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j not in (15,16))
        for j,k in [(15,16),(16,15)]:
            assert a['landmarks'][j][2]==b['landmarks'][j][2]
            if i in (2,3):
                assert b['landmarks'][j][:2]==a['landmarks'][k][:2]
                assert b['landmarks'][j][3]==.9


@pytest.mark.parametrize('case',['confidence','missing','quality','time_gap','overlap'])
def test_unsupported_exchange_is_not_repaired(case):
    f=samples()
    if case=='confidence':f[2]['landmarks'][15][3]=.7
    if case=='missing':f[2]['landmarks']=None
    if case=='quality':f[2]['quality']={'excluded':True}
    if case=='time_gap':
        for row in f[2:]:row['t']+=.2
    if case=='overlap':f[2]['landmarks'][16][:2]=[.63,.49]
    out=refine_wrist_identity(f,1000,1000)
    assert not out[2]['wrist_refinement']['applied']
    assert out[2]['landmarks']==f[2]['landmarks']


def test_fast_motion_of_one_wrist_without_reciprocal_exchange_is_preserved():
    f=samples()[:3];f[2]['landmarks'][15][:2]=[.32,.3]
    out=refine_wrist_identity(f,1000,1000)
    assert not any(r['wrist_refinement']['applied'] for r in out)


def test_hand_overlap_ends_exchange_without_interpolation():
    f=samples();f[3]['landmarks'][15][:2]=[.45,.4];f[3]['landmarks'][16][:2]=[.47,.41]
    out=refine_wrist_identity(f,1000,1000)
    assert out[2]['wrist_refinement']['applied']
    assert out[3]['wrist_refinement']['reason']=='hands_too_close'
    assert out[3]['landmarks']==f[3]['landmarks']
    assert not out[4]['wrist_refinement']['applied']


def test_repair_expires_in_source_time():
    f=samples()[:3]
    for i in range(3,16):
        row=deepcopy(f[-1]);row['t']=i/60;f.append(row)
    out=refine_wrist_identity(f,1000,1000)
    assert out[10]['wrist_refinement']['applied']
    assert not out[12]['wrist_refinement']['applied']
    assert out[12]['landmarks']==f[12]['landmarks']


def test_invalid_time_and_dimensions_are_rejected():
    f=samples();f[2]['t']=f[1]['t']
    with pytest.raises(ValueError,match='timestamps'):refine_wrist_identity(f,1000,1000)
    with pytest.raises(ValueError,match='dimensions'):refine_wrist_identity([],0,1000)
