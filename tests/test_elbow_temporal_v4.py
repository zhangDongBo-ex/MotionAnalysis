from copy import deepcopy
import numpy as np
import pytest
from tests.test_elbow_temporal_v3 import samples
from scripts.elbow_candidate_temporal_v4 import extend_candidates, constrained_blend, fuse_candidates
from scripts.elbow_candidate_temporal_v3 import fuse_candidates as fuse_v3
from scripts.run_elbow_temporal_v2 import trajectory


def outer_samples():
    base,v1,variants=samples()
    v1[1]['offline_elbow_candidate']['failures']=['transform_disagreement']
    v1[13]['offline_elbow_candidate']['failures']=['illumination_jump']
    quality=[dict(mean_luminance=80.,saturated_fraction=.01) for _ in base]
    quality[14]=dict(mean_luminance=180.,saturated_fraction=.4)
    return base,v1,variants,quality


def test_recovers_supported_outer_frames_but_not_flash_or_endpoints():
    a,b,v,q=outer_samples();f,audit=extend_candidates(a,b,v,q,1000,1000)
    assert audit['outer_image_admissions']==[1,13]
    assert f[14]['landmarks']==a[14]['landmarks']
    assert f[0]['landmarks']==a[0]['landmarks']
    assert not b[1]['offline_elbow_candidate']['applied']


@pytest.mark.parametrize('failure',['current_flash','unstable_inside','outside_normal','other_failure','elbow_disagrees'])
def test_no_relaxation_for_other_failure_or_uncertain_exposure(failure):
    a,b,v,q=outer_samples()
    if failure=='current_flash':q[13]['saturated_fraction']=.4
    if failure=='unstable_inside':q[13]['mean_luminance']=140.
    if failure=='outside_normal':q[14]['saturated_fraction']=.01
    if failure=='other_failure':b[13]['offline_elbow_candidate']['failures'].append('head_overlap')
    if failure=='elbow_disagrees':v[1][1]['keypoints'][8][0]+=30
    f,audit=extend_candidates(a,b,v,q,1000,1000)
    assert (1 if failure=='elbow_disagrees' else 13) not in audit['outer_image_admissions']


def test_blend_cannot_increase_existing_zero_added_step_ceiling():
    base=np.column_stack((np.arange(6,dtype=float),np.zeros(6)))
    proposal=base.copy();proposal[2,1]=5
    out,audit=constrained_blend(base,base,proposal,np.ones(6,dtype=bool),np.ones(5)*.5,lambda xy:True)
    assert np.max(np.linalg.norm(np.diff(out,axis=0),axis=1)-1)<=1e-8
    assert audit['weight']==0


def test_no_spatially_unsafe_blend_accepted():
    base=np.column_stack((np.arange(6,dtype=float),np.zeros(6)))
    out,audit=constrained_blend(base,base,base+[0,1],np.ones(6,dtype=bool),np.ones(5),lambda xy:False)
    assert audit['weight']==0 and np.array_equal(out,base)


def test_fusion_preserves_v3_step_ceiling_and_other_coordinates():
    a,b,v,q=outer_samples();before,_=fuse_v3(a,b,v,1000,1000)
    out,audit=fuse_candidates(a,b,v,q,1000,1000)
    old,new=trajectory(a,before,1000,1000),trajectory(a,out,1000,1000)
    assert new['max_added_step_px']<=max(0,old['max_added_step_px'])+1e-8
    assert not new['new_reversals_strict']
    assert all(r['correction_step_px']<=.5*r['baseline_step_px']+1e-5 for r in new['steps'])
    for i,(x,y) in enumerate(zip(a,out)):
        assert all(x['landmarks'][j]==y['landmarks'][j] for j in range(33) if j!=14)
        assert x['landmarks'][14][2:]==y['landmarks'][14][2:]


def test_no_extension_keeps_v3_exactly():
    a,b,v=samples();q=[dict(mean_luminance=80,saturated_fraction=0) for _ in a]
    old,_=fuse_v3(a,b,v,1000,1000);out,audit=fuse_candidates(a,b,v,q,1000,1000)
    assert old==out and audit['outer_image_admissions']==[]
