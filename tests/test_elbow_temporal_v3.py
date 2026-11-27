from copy import deepcopy
import numpy as np
import pytest
from scripts.elbow_candidate_temporal_v3 import bridge_candidates, fuse_candidates
from scripts.run_elbow_temporal_v2 import trajectory


def samples():
    base=[]
    for i in range(15):
        p=[[.5,.1,0,1] for _ in range(33)]
        p[13]=[.2,.4,0,1];p[14]=[.4+.004*i,.4,0,.3]
        base.append(dict(t=round(i/30,5),landmarks=p))
    v1=deepcopy(base);variants=[[] for _ in range(3)]
    for i,f in enumerate(v1):
        admitted=2<=i<=12 and i!=7
        xy=[base[i]['landmarks'][14][0]*1000,395.]
        f['offline_elbow_candidate']=dict(applied=admitted,eligible=admitted,
            failures=['transform_disagreement'] if i==7 else [],candidate_xy=xy,
            checks=dict(torso_px=300,head_exclusion_box=[400,20,600,200],transform_spread_torso=.06))
        if admitted:f['landmarks'][14][1]=.395
        for k,v in enumerate(variants):
            points=np.ones((133,2))*200;points[8]=xy;points[112,0]+=k*9
            v.append(dict(t=f['t'],keypoints=points.tolist()))
    return base,v1,variants


def test_fills_only_isolated_image_supported_hole_and_preserves_temporal_guards():
    a,b,v=samples();old=deepcopy(b)
    frames,audit=fuse_candidates(a,b,v,1000,1000)
    assert b==old and audit['additional_image_admissions']==[7]
    assert not audit['no_new_spatial_admissions']
    tr=trajectory(a,frames,1000,1000)
    assert not tr['new_reversals_strict']
    assert all(s['correction_step_px']<=.5*s['baseline_step_px']+1e-5 for s in tr['steps'])
    for i,(x,y) in enumerate(zip(a,frames)):
        assert all(x['landmarks'][j]==y['landmarks'][j] for j in range(33) if j!=14)
        assert x['landmarks'][14][2:]==y['landmarks'][14][2:]
        if i<2 or i>12:assert x['landmarks']==y['landmarks']
    entry=frames[7]['offline_elbow_temporal_v3']
    assert entry['new_current_image_evidence'] and not entry['original_v1_admitted']
    assert not entry['measurement_approved'] and entry['uses_future_context']


@pytest.mark.parametrize('reason',['illumination','head','identity','peak','quality','confident','two_holes','time_gap','elbow_disagreement','shoulder_disagreement'])
def test_does_not_bridge_other_failures_or_unsupported_gaps(reason):
    a,b,v=samples()
    failures={'illumination':'illumination_jump','head':'head_overlap','identity':'wrist_identity_disagreement','peak':'weak_image_evidence'}
    if reason in failures:b[7]['offline_elbow_candidate']['failures'].append(failures[reason])
    elif reason=='quality':a[7]['quality']={'excluded':True}
    elif reason=='confident':a[7]['landmarks'][14][3]=.8
    elif reason=='two_holes':b[6]['offline_elbow_candidate']['applied']=False
    elif reason=='time_gap':
        for frames in [a,b,*v]:
            for i in range(7,15):frames[i]['t']+=.1
    elif reason=='elbow_disagreement':v[1][7]['keypoints'][8][0]+=20
    elif reason=='shoulder_disagreement':v[1][7]['keypoints'][6][0]+=20
    out,audit=bridge_candidates(a,b,v,1000,1000)
    assert not any(r['accepted'] for r in audit)
    assert out[7]['landmarks']==b[7]['landmarks']


def test_image_candidate_and_timestamps_cannot_be_substituted():
    a,b,v=samples();v[0][7]['keypoints'][8][0]+=1
    with pytest.raises(ValueError,match='mismatch'):bridge_candidates(a,b,v,1000,1000)
    a,b,v=samples();v[1][7]['t']+=.01
    with pytest.raises(ValueError,match='alignment'):bridge_candidates(a,b,v,1000,1000)
