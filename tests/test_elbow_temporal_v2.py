from copy import deepcopy
import numpy as np
import pytest
from scripts.elbow_candidate_temporal_v2 import smooth_candidates, reversal_indices


def samples(stationary=False):
    base=[]
    for i in range(15):
        p=[[.5,.1,0,1] for _ in range(33)]
        p[13]=[.2,.4,0,1];p[14]=[.4+(.004*i if not stationary else 0),.4,0,.3]
        base.append(dict(t=round(i/30,5),landmarks=p))
    v1=deepcopy(base)
    for i in list(range(2,7))+list(range(8,13)):
        v1[i]['landmarks'][14][0]+=.008*np.sin(i)
        v1[i]['landmarks'][14][1]-=.006
        v1[i]['offline_elbow_candidate']=dict(applied=True,checks=dict(torso_px=300,head_exclusion_box=[400,20,600,200]))
    return base,v1


def test_smooths_boundaries_preserves_mask_other_joints_and_low_scores():
    a,b=samples();original=deepcopy(a)
    out,r=smooth_candidates(a,b,1000,1000)
    assert r['changed_frames'] and a==original
    p=np.array([f['landmarks'][14][:2] for f in a])*1000
    q=np.array([f['landmarks'][14][:2] for f in out])*1000
    assert np.all(np.linalg.norm(np.diff(q-p,axis=0),axis=1)<=.5*np.linalg.norm(np.diff(p,axis=0),axis=1)+1e-5)
    assert not reversal_indices(p,q)
    for i,(x,y) in enumerate(zip(a,out)):
        assert all(x['landmarks'][j]==y['landmarks'][j] for j in range(33) if j!=14)
        assert x['landmarks'][14][2:]==y['landmarks'][14][2:]
        if i not in list(range(2,7))+list(range(8,13)):assert x['landmarks']==y['landmarks']
        assert y['offline_elbow_temporal']['measurement_approved'] is False


def test_stationary_sequence_cannot_gain_motion_from_candidate():
    a,b=samples(stationary=True);out,r=smooth_candidates(a,b,1000,1000)
    assert all(x['landmarks']==y['landmarks'] for x,y in zip(a,out))


def test_missing_pose_and_time_gap_do_not_propagate_correction():
    a,b=samples();a[7]['landmarks']=b[7]['landmarks']=None
    for i in range(9,15):a[i]['t']+=1;b[i]['t']+=1
    out,r=smooth_candidates(a,b,1000,1000)
    for i in (6,7,8,9):assert out[i]['landmarks']==a[i]['landmarks']


def test_rechecks_blended_point_for_head_overlap_without_new_switches():
    a,b=samples()
    for f in b:
        if f.get('offline_elbow_candidate'):f['offline_elbow_candidate']['checks']['head_exclusion_box']=[350,350,600,450]
    out,r=smooth_candidates(a,b,1000,1000)
    assert r['post_fusion_spatial_failures']
    assert all(x['landmarks']==y['landmarks'] for x,y in zip(a,out))


@pytest.mark.parametrize('kind',['timestamps','other_joint','confidence','unapproved','nonfinite'])
def test_refuses_misalignment_and_unauthorized_changes(kind):
    a,b=samples()
    if kind=='timestamps':b[3]['t']+=.001
    if kind=='other_joint':b[3]['landmarks'][12][0]+=.1
    if kind=='confidence':b[3]['landmarks'][14][3]=.9
    if kind=='unapproved':b[3]['offline_elbow_candidate']['applied']=False
    if kind=='nonfinite':b[3]['landmarks'][14][0]=float('nan')
    with pytest.raises(ValueError):smooth_candidates(a,b,1000,1000)
