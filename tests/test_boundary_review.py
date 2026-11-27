from copy import deepcopy
import json
from pathlib import Path
import pytest
from scripts.review_refinement_boundaries import review
from scripts.evaluate_pose_annotations import evaluate


def fixture():
    a={'width':100,'height':100,'review_status':'NOT_HUMAN_VERIFIED','joint_indices':{'elbow':0},'frames':[]}
    f={'frames':[]}
    for i in range(3):
        a['frames'].append({'frame_index':i,'t':i/60,'split':'new_corrections' if i==1 else 'boundary_controls',
                            'groups':['boundary_frames'],'elbow':{'xy':[50+i,50],'radius_px':2}})
        f['frames'].append({'t':i/60,'landmarks':[[.5+.01*i,.5,0,1]]})
    c=deepcopy(f);c['frames'][1]['refinement']={'applied':True};c['frames'][1]['landmarks'][0][0]+=.1
    return a,f,c


def test_complete_boundaries_and_dynamic_groups_count_once():
    a,f,c=fixture();r=review(a,f,c)
    assert r['corrected_frames']==r['annotated_corrected_frames']==1
    assert r['boundary_pairs']==2
    assert r['summary']['candidate']['boundary_frames']['elbow']['points']==3
    assert r['summary']['candidate']['new_corrections']['elbow']['mean_distance_px']==10
    assert r['boundaries'][0]['before_step_vector_distance_px']==0
    assert r['boundaries'][0]['after_step_vector_distance_px']==10


def test_missing_corrected_or_adjacent_reference_fails_audit():
    for missing in (0,1,2):
        a,f,c=fixture();a['frames']=[r for r in a['frames'] if r['frame_index']!=missing]
        with pytest.raises(ValueError):review(a,f,c)


def test_v2_preserves_v1_coordinates_and_uncertainty():
    root=Path(__file__).resolve().parents[1]/'annotations'
    v1=json.loads((root/'forehand-60fps-v1.json').read_text(encoding='utf-8'))
    v2=json.loads((root/'forehand-60fps-v2.json').read_text(encoding='utf-8'))
    assert v1['source_sha256']==v2['source_sha256']
    lookup={r['frame_index']:r for r in v2['frames']}
    for old in v1['frames']:
        assert {k:lookup[old['frame_index']][k] for k in old}==old
    assert len(lookup)==27
    assert sum('corrected_frames' in r['groups'] for r in v2['frames'])==19


def test_suppressed_old_boundaries_remain_in_comparison():
    a,f,c=fixture()
    report=review(a,f,f,boundary_source=c)
    assert report['corrected_frames']==0
    assert report['boundary_pairs']==2
    assert all(not edge['candidate_transition'] for edge in report['boundaries'])
    assert all(edge['after_step_px']==edge['before_step_px'] for edge in report['boundaries'])
    c['frames'][0]['t']=-1
    with pytest.raises(ValueError,match='alignment'):
        review(a,f,f,boundary_source=c)
