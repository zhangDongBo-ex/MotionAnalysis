from copy import deepcopy
import pytest
from scripts.build_v7_2_target_review import validate_labels


def fixture():
    t=dict(schema='motion-target-joint-human-review-v1',packet_id='test',dataset_sha256='source',frames=[])
    for i,j in enumerate(('11','14')):
        t['frames'].append(dict(key=f'clip/{i}/{j}',clip_id='clip',frame_index=i,t=i/60,source_sha256='source',image_sha256='image',
            width=100,height=100,target_joint=j,group_id=str(i),joints={j:dict(status='unreviewed',xy=None,uncertainty_px=None)}))
    d=deepcopy(t);d.update(status='HUMAN_REVIEWED',human_attestation=True,
        reviewer=dict(name='Test fixture',kind='general',qualification='',qualification_verified=False,reviewed_at='2026-11-27T00:00:00Z'))
    d['frames'][0]['joints']['11']=dict(status='visible',xy=[25.,30.],uncertainty_px=None)
    d['frames'][1]['joints']['14']['status']='uncertain'
    return t,d


def test_mixed_target_labels_allow_uncertain_without_guess():
    t,d=fixture();assert validate_labels(d,t)==d


@pytest.mark.parametrize('change',['draft','attestation','target','extra_joint','frame','nan','hidden_coordinate','unreviewed','missing_frame'])
def test_invalid_or_incomplete_review_fails_closed(change):
    t,d=fixture()
    if change=='draft':d['status']='DRAFT'
    if change=='attestation':d['human_attestation']=False
    if change=='target':d['frames'][0]['target_joint']='14'
    if change=='extra_joint':d['frames'][0]['joints']['14']=deepcopy(d['frames'][0]['joints']['11'])
    if change=='frame':d['frames'][0]['frame_index']=99
    if change=='nan':d['frames'][0]['joints']['11']['xy'][0]=float('nan')
    if change=='hidden_coordinate':d['frames'][1]['joints']['14']['xy']=[1,2]
    if change=='unreviewed':d['frames'][1]['joints']['14']['status']='unreviewed'
    if change=='missing_frame':d['frames'].pop()
    with pytest.raises(ValueError):validate_labels(d,t)
