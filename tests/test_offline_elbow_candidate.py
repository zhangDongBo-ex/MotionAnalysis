from copy import deepcopy
import numpy as np
import pytest
from backend.metrics import elbow_angle
from scripts.elbow_candidate_policy import screen_frame, select_candidates


def fixture():
    frames=[];variants=[[],[],[]]
    for i in range(7):
        p=[[.5,.15,0,1] for _ in range(33)]
        for j,xy in {11:(.45,.3),12:(.55,.3),23:(.45,.6),24:(.55,.6),
                     13:(.35,.4),14:(.645+.002*i,.35),15:(.3,.5),16:(.7,.4)}.items():p[j][:2]=xy
        p[14][3]=.3
        frames.append(dict(t=round(i/30,5),landmarks=p))
        xy=np.zeros((133,2));score=np.ones(133)*3
        for a,b in [(5,11),(6,12),(7,13),(8,14),(9,15),(10,16),(112,16)]:xy[a]=np.array(p[b][:2])*1000
        xy[8,0]+=5
        for v in variants:v.append(dict(t=round(i/30,5),keypoints=xy.tolist(),scores=score.tolist()))
    quality=[dict(max_adjacent_luminance_step=0,saturated_fraction=0) for _ in frames]
    return frames,variants,quality


def test_accepts_small_supported_observations_preserving_confidence_and_other_joints():
    f,v,q=fixture();original=deepcopy(f)
    out,runs=select_candidates(f,v,1000,1000,q)
    assert f==original and runs[0]['accepted']
    assert [i for i,r in enumerate(out) if r['offline_elbow_candidate']['applied']]==[1,2,3,4,5]
    for i,(a,b) in enumerate(zip(f,out)):
        assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=14)
        assert a['landmarks'][14][2:]==b['landmarks'][14][2:]
        assert elbow_angle(b,'right',1000,1000) is None
        if 1<=i<=5:assert b['landmarks'][14][:2]==(np.array(v[0][i]['keypoints'][8])/1000).tolist()


@pytest.mark.parametrize('case,reason',[
    ('collapse','near_opposite_elbow'),('mirror','transform_disagreement'),
    ('head','head_overlap'),('flash','illumination_jump'),
    ('nan','rtmw_nonfinite'),('confidence','retain_confident_baseline'),
    ('root','wrist_identity_disagreement'),('outside','arm_out_of_frame')])
def test_rejects_bad_image_evidence_including_common_mode_wrong_arm(case,reason):
    f,v,q=fixture()
    if case=='collapse':
        for variant in v:variant[3]['keypoints'][8]=deepcopy(variant[3]['keypoints'][7])
    if case=='mirror':v[2][3]['keypoints'][8][0]+=200
    if case=='head':
        for variant in v:variant[3]['keypoints'][8]=[500,150]
    if case=='flash':q[3]['max_adjacent_luminance_step']=90
    if case=='nan':v[0][3]['keypoints'][8][0]=float('nan')
    if case=='confidence':f[3]['landmarks'][14][3]=.9
    if case=='root':v[0][3]['keypoints'][112]=[400,500]
    if case=='outside':
        for variant in v:variant[3]['keypoints'][8]=[-10,300]
    a=screen_frame(f[3],[var[3] for var in v],1000,1000,q[3])
    assert not a['eligible'] and reason in a['failures']


def test_rejects_entire_supported_run_with_abrupt_entry_without_blending():
    f,v,q=fixture()
    for variant in v:
        for row in variant:row['keypoints'][8][0]+=20
    out,runs=select_candidates(f,v,1000,1000,q)
    assert 'correction_step' in runs[0]['failures']
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(f,out))


def test_time_alignment_is_exact_and_large_gaps_cannot_be_bridged():
    f,v,q=fixture();v[1][2]['t']+=.001
    with pytest.raises(ValueError,match='alignment'):select_candidates(f,v,1000,1000,q)
    f,v,q=fixture()
    for i in range(3,7):
        f[i]['t']+=.5
        for variant in v:variant[i]['t']=f[i]['t']
    out,runs=select_candidates(f,v,1000,1000,q)
    assert not any(r['offline_elbow_candidate']['applied'] for r in out)
