from copy import deepcopy
import numpy as np
import pytest
from scripts.joint_availability_v6 import JOINT_MAP, frame_evidence, gate_sequence, annotate


def sample():
    p=np.zeros((33,4));p[:,3]=.99;p[:,:2]=[.5,.15]
    for j,xy in {11:(.4,.3),12:(.6,.3),23:(.4,.65),24:(.6,.65),13:(.25,.4),14:(.75,.4),15:(.2,.55),16:(.8,.55)}.items():p[j,:2]=xy
    xy=np.zeros((133,2));scores=np.ones(133)*4
    for j,k in JOINT_MAP.items():xy[k]=p[j,:2]*1000
    xy[91]=xy[9];xy[112]=xy[10]
    f=dict(t=0.,landmarks=p.tolist(),quality=dict(excluded=False))
    variants=[dict(keypoints=xy.tolist(),scores=scores.tolist()) for _ in range(3)]
    return f,variants,dict(saturated_fraction=.01)


def sequence(n=12):
    f,v,q=sample();ev=frame_evidence(f,v,q,1000,1000)
    assert all(x['evidence_supported'] for x in ev.values())
    return [deepcopy(ev) for _ in range(n)],np.arange(n)/60


def test_confidence_alone_cannot_recover_and_no_backfill():
    e,t=sequence()
    for i in (4,5):e[i]['14'].update(evidence_supported=False,reasons=['weak_joint_image_evidence'])
    rows,events=gate_sequence(e,t)
    assert [i for i,r in enumerate(rows) if r['14']['review_available']]==[3,9,10,11]
    assert rows[6]['14']['state']=='confirming' and not rows[8]['14']['review_available']
    assert rows[3]['11']['review_available'] and rows[5]['11']['review_available']
    assert [x['index'] for x in events if x['joint']==14 and x['event']=='available']==[3,9]


def test_isolated_good_frames_and_tail_cannot_reopen():
    e,t=sequence()
    for i in (4,6,8,10):e[i]['14'].update(evidence_supported=False,reasons=['weak_joint_image_evidence'])
    rows,_=gate_sequence(e,t)
    assert not any(r['14']['review_available'] for r in rows[4:])


def test_gap_resets_confirmation_without_cross_gap_edge():
    e,t=sequence();t[5:]+=.2
    rows,events=gate_sequence(e,t)
    assert not rows[5]['14']['review_available'] and rows[8]['14']['review_available']
    assert rows[8]['14']['segment_id']!=rows[4]['14']['segment_id']


def test_joint_specific_image_failure_does_not_hide_whole_person():
    f,v,q=sample();v[1]['scores'][8]=1
    e=frame_evidence(f,v,q,1000,1000)
    assert not e['14']['evidence_supported']
    assert all(e[str(j)]['evidence_supported'] for j in JOINT_MAP if j!=14)


def test_projected_overlap_blocks_even_agreeing_high_confidence_predictions():
    f,v,q=sample();f['landmarks'][14][:2]=[.5,.46]
    for o in v:o['keypoints'][8]=[500,460]
    e=frame_evidence(f,v,q,1000,1000)
    assert 'torso_overlap_risk' in e['14']['reasons']
    f['landmarks'][16][:2]=[.5,.15]
    for o in v:o['keypoints'][10]=o['keypoints'][112]=[500,150]
    assert 'head_overlap_risk' in frame_evidence(f,v,q,1000,1000)['16']['reasons']


def test_missing_image_or_pose_and_opposite_wrist_ambiguity_fail_closed():
    f,v,q=sample();v[0]['keypoints']=None
    assert all(not r['evidence_supported'] for r in frame_evidence(f,v,q,1000,1000).values())
    f,v,q=sample()
    for o in v:o['keypoints'][9]=o['keypoints'][10]
    assert 'wrists_identity_ambiguous' in frame_evidence(f,v,q,1000,1000)['16']['reasons']
    f['landmarks']=None
    assert all('pose_missing_or_nonfinite' in r['reasons'] for r in frame_evidence(f,v,q,1000,1000).values())


def test_preserves_coordinates_confidences_and_causal_prefix():
    f,v,q=sample();frames=[dict(deepcopy(f),t=i/60) for i in range(12)]
    variants=[[deepcopy(o) for _ in frames] for o in v]
    saved=deepcopy(frames)
    full,_=annotate(frames,variants,[q]*12,1000,1000)
    prefix,_=annotate(frames[:8],[x[:8] for x in variants],[q]*8,1000,1000)
    assert prefix==full[:8] and frames==saved
    assert all(a['landmarks']==b['landmarks'] for a,b in zip(frames,full))
    assert full[2]['joint_availability_v6']['14']['review_xy'] is None
    assert full[3]['joint_availability_v6']['14']['review_xy']==f['landmarks'][14][:2]
    assert not any(x['measurement_approved'] for r in full for x in r['joint_availability_v6'].values())


def test_bad_alignment_and_timing_rejected():
    e,t=sequence();t[3]=t[2]
    with pytest.raises(ValueError):gate_sequence(e,t)
    f,v,q=sample()
    with pytest.raises(ValueError):annotate([f],[[v[0]]],[q],1000,1000)


def test_rate_aware_confirmation_at_30fps_and_hard_quality_loss():
    e,_=sequence();rows,_=gate_sequence(e,np.arange(12)/30)
    assert not rows[1]['14']['review_available'] and rows[2]['14']['review_available']
    f,v,q=sample();q['saturated_fraction']=.4
    assert all(r['reasons']==['overexposed'] for r in frame_evidence(f,v,q,1000,1000).values())
