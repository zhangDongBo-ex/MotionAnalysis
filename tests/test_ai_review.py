from copy import deepcopy
import pytest
from scripts.build_ai_review import expand_observations
from scripts.independent_review import validate_labels
from scripts.run_independent_validation import OUT, read


def fixture():
    frame = {'key':'clip/5','clip_id':'clip','frame_index':5,'t':.1,
             'source_sha256':'source','image_sha256':'image','image':'raw.png','width':100,'height':100}
    template = {'schema':'motion-human-review-v1','packet_id':'test','dataset_sha256':'hash','frames':[frame]}
    observations = {'dataset_sha256':'hash','human_attestation':False,'reviewer_type':'AI',
                    'groups':[{'clip_id':'clip','range':[0,10],'phase':'candidate','priority':'high',
                               'rules':['R1'],'observation':'blur','next_check':'check visibility'}]}
    return observations, template


def test_ai_triage_never_creates_ground_truth_coordinates():
    observations, template = fixture()
    row = expand_observations(observations,template)[0]
    assert row['coordinate_labels'] is None
    assert row['human_review_required'] is True
    assert row['technique_verdict']=='NOT_SCORED'
    labels = {**template,'status':'AI_TRIAGED_NOT_HUMAN_LABELLED','human_attestation':False,'frames':[row]}
    with pytest.raises(ValueError,match='Actual human'):
        validate_labels(labels,template)


def test_no_unreviewed_frame_can_silently_inherit_a_visual_opinion():
    observations, template = fixture()
    observations['groups'][0]['range']=[6,10]
    with pytest.raises(ValueError,match='Exactly one'):
        expand_observations(observations,template)
    observations['groups'][0]['range']=[0,10]
    observations['groups'].append(deepcopy(observations['groups'][0]))
    with pytest.raises(ValueError,match='Exactly one'):
        expand_observations(observations,template)


def test_report_rejects_human_attestation_and_source_mismatch():
    observations, template = fixture()
    observations['human_attestation']=True
    with pytest.raises(ValueError,match='AI-only'):
        expand_observations(observations,template)
    observations['human_attestation']=False
    observations['dataset_sha256']='different'
    with pytest.raises(ValueError,match='another dataset'):
        expand_observations(observations,template)
