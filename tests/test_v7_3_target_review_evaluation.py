from copy import deepcopy
import pytest
from scripts.evaluate_v7_3_target_review import merge_latest,scored


def row(status='uncertain',index=154):
    return dict(clip_id='test',index=index,joint=14,human_status=status,available={'v7_2':False,'v7_3':True})


def test_rereview_replaces_unknown_once_and_preserves_history_without_mutation():
    old=[row()];new=[row('visible'),row('visible',155)];original=deepcopy((old,new))
    combined,history=merge_latest(old,new)
    assert len(combined)==2 and len(history)==1
    assert history[0]['previous']['human_status']=='uncertain'
    assert history[0]['latest']['human_status']=='visible'
    assert all(r['improvement_vs_v7_2'] for r in combined)
    assert (old,new)==original


def test_uncertain_is_not_a_success_or_failure():
    r=scored(row())
    assert not r['improvement_vs_v7_2'] and not r['regression_vs_v7_2'] and not r['remaining_conflict']


def test_definite_disagreement_requires_adjudication():
    with pytest.raises(ValueError,match='adjudication'):merge_latest([row('visible')],[row('occluded')])


def test_duplicate_within_one_batch_rejected():
    with pytest.raises(ValueError,match='Duplicate'):merge_latest([row(),row()],[])


def test_hidden_visible_is_regression_and_out_of_frame_release_is_error():
    r=row('visible');r['available']={'v7_2':True,'v7_3':False}
    assert scored(r)['regression_vs_v7_2']
    assert scored(row('out_of_frame'))['remaining_conflict']
