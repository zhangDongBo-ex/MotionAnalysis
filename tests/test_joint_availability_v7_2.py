from copy import deepcopy
import pytest
from tests.test_joint_availability_v6 import sample
from scripts.joint_availability_v7_2 import evidence_sequence,annotate
from scripts.joint_review_stability_v7_1 import available_runs,is_short


def inputs(n=8):
    f,v,q=sample();frames=[dict(deepcopy(f),t=i/60) for i in range(n)]
    variants=[[dict(deepcopy(o),t=i/60) for i in range(n)] for o in v]
    return frames,variants,[deepcopy(q) for _ in frames],deepcopy(frames)


def ev(args):return evidence_sequence(*args,1000,1000,1000)[0]


def elbow(args,i,x=.64,z=.2,j=14):
    f,v,q,b=args;k=8 if j==14 else 7
    for a in (f,b):a[i]['landmarks'][j][:3]=[x,.45,z]
    for variant in v:variant[i]['keypoints'][k]=[x*1000,450]


@pytest.mark.parametrize('j',[11,12])
def test_shoulder_deadband_is_symmetric_and_requires_strong_enter_clear_exit(j):
    args=inputs(4);f,v,q,b=args
    for i,z in enumerate([.22,.3,.22,.12]):
        f[i]['landmarks'][j][2]=b[i]['landmarks'][j][2]=z
    rows=ev(args)
    assert [r[str(j)]['checks']['shoulder_risk_latched'] for r in rows]==[False,True,True,False]
    assert all(r[str(23-j)]['evidence_supported'] for r in rows)


def test_shoulder_disagreement_still_blocked():
    args=inputs(1);args[0][0]['landmarks'][11][2]=.3;args[3][0]['landmarks'][11][2]=-.3
    assert 'shoulder_depth_order_ambiguous' in ev(args)[0]['11']['reasons']


@pytest.mark.parametrize('j',[13,14])
def test_elbow_does_not_recover_when_risk_signal_only_falls_below_threshold(j):
    args=inputs(3)
    for i,z in enumerate([.2,.04,0.]):elbow(args,i,z=z,j=j)
    rows=ev(args)
    assert all(r[str(j)]['checks']['elbow_risk_latched'] for r in rows)
    assert 'elbow_occlusion_clearance_unconfirmed' in rows[2][str(j)]['reasons']


@pytest.mark.parametrize('clearance',['outside','foreground'])
def test_positive_clearance_releases_elbow(clearance):
    args=inputs(3);elbow(args,0);elbow(args,1,z=0)
    elbow(args,2,x=.75 if clearance=='outside' else .64,z=0 if clearance=='outside' else -.2)
    rows=ev(args)
    assert rows[1]['14']['checks']['elbow_risk_latched']
    assert rows[2]['14']['checks']['elbow_positive_clearance'] and rows[2]['14']['evidence_supported']


def test_clearance_cannot_ignore_bad_image_or_reverse_context():
    args=inputs(4);elbow(args,0)
    args[1][0][1]['scores'][8]=1
    args[3][2]['landmarks'][14][3]=.2
    args[3][3]['landmarks'][14][0]=.4
    rows=ev(args)
    assert all(r['14']['checks']['elbow_risk_latched'] for r in rows)


def test_unknown_context_and_source_gap_do_not_erase_latched_risk():
    args=inputs(3);elbow(args,0);elbow(args,1,z=0);elbow(args,2,z=0)
    args[3][1]['landmarks'][11][3]=.1
    for series in [args[0],args[3]]+args[1]:series[2]['t']+=.2
    rows=ev(args)
    assert rows[1]['14']['checks']['elbow_risk_latched'] and rows[2]['14']['checks']['elbow_risk_latched']


def test_output_preserves_archive_and_enforces_frozen_no_flash_filter():
    args=inputs(12)
    for i in range(3,8):elbow(args,i,z=.2 if i==3 else 0)
    for f in args[0]:f['joint_availability_v7']={'archived':'keep'}
    original=deepcopy(args);out,audit=annotate(*args,1000,1000,1000)
    assert args==original
    for f,o in zip(args[0],out):
        assert f['landmarks']==o['landmarks'] and o['joint_availability_v7']==f['joint_availability_v7']
    assert all(not out[i]['joint_review_v7_2']['14']['review_available'] for i in range(3,8))
    for j in range(11,17):assert all(not is_short(out,a,b) for a,b in available_runs(out,'joint_review_v7_2',j))


def test_variant_timestamp_mismatch_rejected():
    args=inputs();args[1][0][2]['t']+=.1
    with pytest.raises(ValueError):ev(args)
