from copy import deepcopy
import numpy as np
from tests.test_elbow_temporal_v4 import outer_samples
from scripts.elbow_candidate_segmented_v5 import segment_reviews,fuse_candidates
from scripts.elbow_candidate_temporal_v4 import fuse_candidates as fuse_v4
from scripts.run_elbow_temporal_v2 import trajectory


def sequence():
    a,b,v,q=outer_samples()
    for f in b:f['offline_elbow_candidate'].update(eligible=True,applied=False)
    for x in q:x.update(saturated_fraction=.01,mean_luminance=80)
    return a,b,q


def test_flash_requires_three_consecutive_observed_recovery_frames():
    a,b,q=sequence();q[4]['saturated_fraction']=.4
    b[6]['offline_elbow_candidate']['eligible']=False
    mask,reasons,segments=segment_reviews(a,b,q)
    assert segments==[[0,3],[7,14]]
    assert not mask[4:7].any() and mask[7:].all()
    assert reasons[4]==['overexposed'] and reasons[5]==['recovery_unconfirmed']


def test_one_recovered_frame_at_end_cannot_reopen_track():
    a,b,q=sequence();q[12]['saturated_fraction']=.4
    b[13]['offline_elbow_candidate']['eligible']=False
    mask,_,segments=segment_reviews(a,b,q)
    assert segments==[[0,11]] and not mask[12:].any()


def test_missing_pose_and_time_gap_break_context():
    a,b,q=sequence();a[4]['landmarks']=None
    for i in range(10,len(a)):a[i]['t']+=.2
    mask,_,segments=segment_reviews(a,b,q)
    assert segments==[[0,3],[5,9],[10,14]]
    assert not mask[4]


def test_segmentation_is_not_a_confidence_promotion():
    a,b,q=sequence()
    assert all(f['landmarks'][14][3]<.6 for f in a)
    mask,_,segments=segment_reviews(a,b,q)
    assert mask.all() and segments==[[0,14]]


def test_fusion_preserves_invalid_coordinates_and_bounds_valid_edges():
    a,b,v,q=outer_samples();old,_=fuse_v4(a,b,v,q,1000,1000)
    out,audit=fuse_candidates(a,b,v,q,old,1000,1000)
    assert audit['invalid_frames']==[14]
    assert out[14]['landmarks']==old[14]['landmarks']
    assert out[14]['offline_elbow_segment_v5']['review_xy'] is None
    before=trajectory(a[:14],old[:14],1000,1000);after=trajectory(a[:14],out[:14],1000,1000)
    assert after['max_added_step_px']<=max(0,before['max_added_step_px'])+1e-8
    assert not after['new_reversals_strict']
    for x,y in zip(a,out):
        assert all(x['landmarks'][j]==y['landmarks'][j] for j in range(33) if j!=14)
        assert x['landmarks'][14][2:]==y['landmarks'][14][2:]
        assert not y['offline_elbow_segment_v5']['measurement_approved']


def test_no_observation_loss_keeps_v4_coordinates_exactly():
    a,b,v,q=outer_samples();q[-1]['saturated_fraction']=.01
    old,_=fuse_v4(a,b,v,q,1000,1000)
    out,audit=fuse_candidates(a,b,v,q,old,1000,1000)
    assert audit['invalid_frames']==[]
    assert all(x['landmarks']==y['landmarks'] for x,y in zip(old,out))
