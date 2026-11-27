from copy import deepcopy
import pytest
from scripts.joint_availability_v7_6_2 import refine,ADJUSTMENT,support


def sample(peaks,shown=None,step=.02):
    frames=[];proposal=[];reverse=[];shown=shown or [False]*len(peaks)
    for i,peak in enumerate(peaks):
        row=dict(review_available=False,evidence_supported=False,state='uncertain',segment_id=None,measurement_approved=False,uses_future_context=True,
            reasons=['torso_core_overlap_risk'],evidence_adjustments=[ADJUSTMENT] if peak>=3.75 else [],strong_exterior_evidence=False,review_xy=None,display_suppressed=False,
            checks=dict(five_view_min_peak=peak,five_view_spread_torso=.005,five_view_agreement_torso=.02,reverse_agreement_torso=.02,depth_behind_front_torso=[-.8,-.8],foreshortened_forearm_risk=False))
        records={str(j):deepcopy(row) for j in range(11,17)}
        records['14'].update(review_available=shown[i],state='supported' if shown[i] else 'uncertain',segment_id=0 if shown[i] else None)
        f=dict(t=i*step,landmarks=[[.5,.5,0.,.95] for _ in range(33)],joint_review_v7_6_1=records)
        p=deepcopy(f);p['joint_availability_v7_6']=deepcopy(records)
        # Only one elbow has usable foreground evidence in the fixture.
        p['joint_availability_v7_6']['13']['checks']['foreshortened_forearm_risk']=True
        frames.append(f);proposal.append(p);reverse.append(dict(t=f['t'],landmarks=deepcopy(f['landmarks'])))
    return frames,proposal,reverse


def mask(fs):return [f['joint_review_v7_6_2']['14']['review_available'] for f in fs]


def test_three_strict_frames_enter_without_backfilling_seed_frames():
    args=sample([4.]*7);original=deepcopy(args);fs,_=refine(*args,'entry')
    assert mask(fs)==[False,False,True,True,True,True,True] and args==original
    for a,b in zip(args[0],fs):
        for j in ['11','12','13','15','16']:assert a['joint_review_v7_6_1'][j]==b['joint_review_v7_6_2'][j]


def test_hold_is_bounded_from_last_strict_frame_not_recursively_extended():
    args=sample([4.,4.,4.,3.5,3.5,3.5,3.5],[True,True,True,False,False,False,False]);fs,_=refine(*args,'hold')
    assert mask(fs)==[True,True,True,True,True,False,False]


def test_weak_images_cannot_start_a_recovery_without_a_shown_anchor():
    fs,_=refine(*sample([3.5]*8),'both');assert not any(mask(fs))


@pytest.mark.parametrize('failure',['hard_failure','depth_loss','spatial_disagreement','reverse_low_confidence','missing_checks'])
def test_current_evidence_failure_stops_hold_immediately(failure):
    args=sample([4.,4.,4.,3.5,3.5],[True,True,True,False,False]);r=args[1][3]['joint_availability_v7_6']['14']
    if failure=='hard_failure':r['reasons'].append('existing_quality_excluded')
    elif failure=='depth_loss':r['checks']['depth_behind_front_torso']=[-.1,-.1]
    elif failure=='spatial_disagreement':r['checks']['five_view_agreement_torso']=.2
    elif failure=='reverse_low_confidence':args[2][3]['landmarks'][14][3]=.1
    else:r['checks'].pop('five_view_min_peak')
    fs,_=refine(*args,'hold');assert mask(fs)==[True,True,True,False,False]


def test_time_gap_resets_hold_anchor():
    args=sample([4.,4.,4.,3.5],[True,True,True,False])
    for fs in args:fs[3]['t']=.2
    fs,_=refine(*args,'hold');assert mask(fs)==[True,True,True,False]


def test_three_frames_alone_do_not_override_elapsed_confirmation_time():
    fs,_=refine(*sample([4.]*12,step=.01),'entry');assert mask(fs)[:4]==[False]*4 and mask(fs)[4:]==[True]*8


def test_nan_checks_and_changed_coordinates_rejected():
    args=sample([4.]*7);r=args[1][0]['joint_availability_v7_6']['14'];r['checks']['five_view_min_peak']=float('nan')
    assert support(r,args[0][0],args[2][0],14)==(False,False)
    args[1][0]['landmarks'][14][0]=.4
    with pytest.raises(ValueError,match='coordinates'):refine(*args,'both')
