from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import pytest

from scripts.independent_review import blank_joints, review_indices, validate_labels
from scripts.run_independent_validation import verify_hashes


def example():
    template = {'schema': 'motion-human-review-v1', 'packet_id': 'test', 'dataset_sha256': 'dataset',
                'status': 'DRAFT', 'human_attestation': False,
                'reviewer': {'name': '', 'reviewed_at': ''},
                'frames': [{'key': 'clip/3', 'clip_id': 'clip', 'frame_index': 3, 't': .05,
                            'source_sha256': 'source', 'image_sha256': 'image', 'width': 100, 'height': 80,
                            'joints': blank_joints()}]}
    reviewed = deepcopy(template)
    reviewed.update(status='HUMAN_REVIEWED', human_attestation=True,
                    reviewer={'name': 'Test reviewer (synthetic test fixture)',
                              'reviewed_at': datetime.now(timezone.utc).isoformat()})
    for point in reviewed['frames'][0]['joints'].values():
        point.update(status='visible', xy=[40, 30], uncertainty_px=3)
    return template, reviewed


def test_queue_covers_every_changed_frame_and_both_boundaries():
    assert review_indices([2, 8], [0, 4, 5, 9], 10) == [0, 1, 2, 3, 4, 5, 6, 8, 9]
    with pytest.raises(ValueError):
        review_indices([10], [], 10)


def test_empty_packet_cannot_be_used_as_human_ground_truth():
    template, reviewed = example()
    with pytest.raises(ValueError, match='Actual human'):
        validate_labels(template, template)
    reviewed['reviewer']['name'] = ' '
    with pytest.raises(ValueError, match='Reviewer name'):
        validate_labels(reviewed, template)


@pytest.mark.parametrize('key,value', [('source_sha256', 'other'), ('frame_index', 4),
                                     ('t', .06), ('image_sha256', 'other')])
def test_changed_reference_identity_is_rejected(key, value):
    template, reviewed = example()
    reviewed['frames'][0][key] = value
    with pytest.raises(ValueError, match='identity changed'):
        validate_labels(reviewed, template)


@pytest.mark.parametrize('xy', [[float('nan'), 30], [100, 30], [-.01, 30], [40, 80], [True, 30]])
def test_visible_coordinates_must_be_finite_and_inside_original_image(xy):
    template, reviewed = example()
    reviewed['frames'][0]['joints']['16']['xy'] = xy
    with pytest.raises(ValueError):
        validate_labels(reviewed, template)


def test_invisible_points_remain_unlabelled_and_all_six_joints_are_reviewed():
    template, reviewed = example()
    reviewed['frames'][0]['joints']['16'].update(status='occluded', xy=None, uncertainty_px=None)
    assert validate_labels(reviewed, template) is reviewed
    reviewed['frames'][0]['joints']['16']['xy'] = [40, 30]
    with pytest.raises(ValueError, match='guessed coordinates'):
        validate_labels(reviewed, template)
    reviewed['frames'][0]['joints'] = blank_joints()
    with pytest.raises(ValueError, match='Unreviewed'):
        validate_labels(reviewed, template)


def test_frozen_manifest_detects_edits(tmp_path):
    source = tmp_path/'algorithm.py'
    source.write_text('frozen', encoding='utf-8')
    manifest = {'code_sha256': {'algorithm.py': hashlib.sha256(source.read_bytes()).hexdigest()},
                'model_sha256': {}}
    verify_hashes(manifest, tmp_path)
    source.write_text('tuned', encoding='utf-8')
    with pytest.raises(ValueError, match='Frozen file changed'):
        verify_hashes(manifest, tmp_path)
