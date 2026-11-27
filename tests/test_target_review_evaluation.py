from copy import deepcopy
import pytest
from scripts.evaluate_v7_2_target_review import compare
from scripts.run_joint_availability_v7_2 import metrics,FIELDS


def sample():
    labels={'frames':[]};models={'clip':[]}
    for i,(status,old,new) in enumerate([('visible',False,True),('occluded',False,True),('uncertain',True,False)]):
        labels['frames'].append(dict(clip_id='clip',frame_index=i,t=i/60,target_joint='11',group_id='group',width=100,height=100,
            image='image.png',joints={'11':dict(status=status,xy=[10,20] if status=='visible' else None,uncertainty_px=None)}))
        f=dict(t=i/60,landmarks=[[.1,.2,0,1] for _ in range(33)])
        for v,field in FIELDS.items():f[field]={'11':dict(review_available=new if v=='v7_2' else old,reasons=[])}
        models['clip'].append(f)
    return labels,models


def test_improvements_regressions_and_uncertain_are_separate():
    labels,models=sample();original=deepcopy((labels,models));rows=compare(labels,models)
    assert sum(r['improvement_vs_v7_1'] for r in rows)==1
    assert sum(r['regression_vs_v7_1'] for r in rows)==1
    assert not rows[2]['remaining_conflict'] and rows[2]['coordinate_error_px'] is None
    assert metrics(rows)['v7_2']['occluded_available']==1
    assert metrics(rows)['v7_2']['visible_hidden']==0
    assert (labels,models)==original


def test_coordinate_distance_is_diagnostic_even_when_hidden():
    labels,models=sample();models['clip'][0]['joint_review_v7_2']['11']['review_available']=False
    row=compare(labels,models)[0]
    assert row['coordinate_error_px']==0 and row['remaining_conflict']


def test_time_misalignment_rejected():
    labels,models=sample();models['clip'][0]['t']=1
    with pytest.raises(AssertionError):compare(labels,models)
