from copy import deepcopy
from datetime import datetime, timezone
import pytest
from scripts.build_compact_review import select_frames
from scripts.independent_review import blank_joints, validate_labels


def test_all_changed_frames_and_six_boundary_frames_are_selected_without_prefills():
    changed_a=[109,110,111,*range(114,123)]
    run={'clips':[{'id':'a','status':'COMPLETED','changed_frames':changed_a,'frame_count':168},
                  {'id':'b','status':'COMPLETED','changed_frames':[101,102,103,104],'frame_count':160},
                  {'id':'c','status':'COMPLETED','changed_frames':[],'frame_count':96}]}
    template={'frames':[{'clip_id':c,'frame_index':i,'joints':{'prefilled':True},'phase':'contact','note':'AI answer'}
                        for c,n in [('a',168),('b',160),('c',96)] for i in range(n)]}
    rows=select_frames(template,run)
    assert len(rows)==22
    assert [r['frame_index'] for r in rows if r['clip_id']=='a']==list(range(108,124))
    assert [r['frame_index'] for r in rows if r['clip_id']=='b']==list(range(100,106))
    assert all(r['joints']==blank_joints() and r['phase']=='uncertain' and r['note']=='' for r in rows)
    assert template['frames'][0]['note']=='AI answer'
    template['frames']=[r for r in template['frames'] if not (r['clip_id']=='a' and r['frame_index']==108)]
    with pytest.raises(ValueError,match='missing'):
        select_frames(template,run)


def test_general_human_is_accepted_but_coach_certification_cannot_be_self_granted():
    template={'schema':'motion-human-review-v1','packet_id':'critical-22','dataset_sha256':'test',
              'reviewer_profile_required':True,'frames':[]}
    labels={**deepcopy(template),'status':'HUMAN_REVIEWED','human_attestation':True,
            'reviewer':{'name':'Synthetic test only','reviewed_at':datetime.now(timezone.utc).isoformat(),
                        'kind':'general','qualification':'','qualification_verified':False}}
    assert validate_labels(labels,template) is labels
    labels['reviewer'].update(kind='coach',qualification='Self reported')
    assert validate_labels(labels,template) is labels
    labels['reviewer']['qualification_verified']=True
    with pytest.raises(ValueError,match='cannot certify'):
        validate_labels(labels,template)
    labels['reviewer']['qualification_verified']=False
    labels['reviewer']['kind']='AI'
    with pytest.raises(ValueError,match='role required'):
        validate_labels(labels,template)
