from copy import deepcopy
import pytest
from scripts.joint_review_stability_v7_1 import stable_review,available_runs,is_short
from scripts.joint_availability_v6 import JOINT_MAP


def sample(times,shown=None):
    shown=set(range(len(times))) if shown is None else set(shown)
    return [dict(t=t,landmarks=[[.1,.2,.3,.9] for _ in range(33)],joint_availability_v7={str(j):dict(
        review_available=i in shown,evidence_supported=True,strong_exterior_evidence=True,
        state='supported' if i in shown else 'confirming',segment_id=0 if i in shown else None,
        reasons=[] if i in shown else ['recovery_unconfirmed'],review_xy=[.1,.2] if i in shown else None,
        measurement_approved=False) for j in JOINT_MAP}) for i,t in enumerate(times)]


@pytest.mark.parametrize('n',[1,2,3])
def test_short_strong_runs_are_suppressed_even_at_tail(n):
    f=sample([i/60 for i in range(n)]);out,removed=stable_review(f)
    assert len(removed)==6
    assert all(not r['review_available'] and r['display_suppressed'] and r['evidence_supported']
        and r['state']=='display_suppressed' and r['review_xy'] is None for x in out for r in x['joint_review_v7_1'].values())
    assert all(r['review_available'] for x in out for r in x['joint_availability_v7'].values())


def test_stable_runs_keep_original_entry_exit_without_padding():
    f=sample([i/60 for i in range(10)],range(2,8));original=deepcopy(f)
    out,removed=stable_review(f)
    assert not removed and f==original
    for a,b in zip(f,out):
        assert a['landmarks']==b['landmarks'] and a['joint_availability_v7']==b['joint_availability_v7']
        for j in JOINT_MAP:assert a['joint_availability_v7'][str(j)]['review_available']==b['joint_review_v7_1'][str(j)]['review_available']


def test_hidden_frame_never_filled_to_join_two_flashes():
    f=sample([i/60 for i in range(9)],[1,2,4,5,6]);out,_=stable_review(f)
    assert not any(x['joint_review_v7_1']['14']['review_available'] for x in out)
    assert out[3]['joint_review_v7_1']['14']['reasons']==['recovery_unconfirmed']


@pytest.mark.parametrize('mode',['timestamp_gap','segment_change'])
def test_separate_runs_cannot_be_combined_to_pass_duration(mode):
    f=sample([i/60 for i in range(4)])
    if mode=='timestamp_gap':
        for x in f[2:]:x['t']+=.2
    else:
        for x in f[2:]:
            for r in x['joint_availability_v7'].values():r['segment_id']=1
    out,_=stable_review(f)
    assert not any(x['joint_review_v7_1']['14']['review_available'] for x in out)


def test_actual_timestamps_not_nominal_frame_count():
    f=sample([0,.01,.02,.03]);assert stable_review(f)[1]
    f=sample([0,.01667,.03333,.05]);out,removed=stable_review(f);assert not removed
    assert available_runs(out,'joint_review_v7_1',14)==[[0,3]] and not is_short(out,0,3)


@pytest.mark.parametrize('times',[[0,0],[.1,0],[0,float('nan')]])
def test_invalid_times_rejected(times):
    with pytest.raises(ValueError):stable_review(sample(times))


def test_empty_clip_and_idempotent_filter():
    assert stable_review([])==([],[])
    out,removed=stable_review(sample([i/60 for i in range(5)]))
    assert stable_review(out)==(out,removed)
