"""Package six post-hoc AI references for separate human review of frozen v3/v4.

Never changes the original 15-frame reviews or reruns/reselects the candidates.
"""
import copy
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import JOINTS, SUPPLEMENTAL_DATASETS, load_state, validate_frames

QA = ROOT/'data/qa'
OUT = QA/'teaching-v4-extra-review'
V3 = QA/'teaching-heavy-stable-v3'
V4 = QA/'teaching-heavy-stable-v4'
SPECS = [('A', 'teaching-elbow-v1', 'teaching-elbow-v4-extra', [4, 19]),
         ('B', 'teaching-arm-v1', 'teaching-arm-v4-extra', [18, 77, 78, 118])]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def main():
    assert not (OUT/'manifest.json').exists(), 'A completed review package already exists.'
    references = read(OUT/'visual-reference.json')
    assert references['kind'] == 'ai' and not references['human_attestation']
    protected = read(V4/'plan.json')['protected_hashes']
    protected = {**protected, **read(V4/'plan.json')['code_sha256']}
    for label, original, dataset, indices in SPECS:
        for version in (V3, V4):
            for name in ('result.json', 'summary.json'):
                path = version/label/name
                protected[str(path.relative_to(ROOT))] = sha(path)
        for key in ('directory', 'comparison'):
            assert not (ROOT/SUPPLEMENTAL_DATASETS[dataset][key]).exists(), 'Do not overwrite an existing package.'
        original_state = load_state(original)
        assert original_state['kind'] == 'human' and original_state['summary']['confirmed'] == 15
        write(OUT/f'{label}-original-state.json', original_state)
    for path, expected in protected.items():
        assert sha(ROOT/path) == expected, path
    frozen = {'created_at': datetime.now(timezone.utc).isoformat(),
              'visual_reference_sha256': sha(OUT/'visual-reference.json'),
              'script_sha256': sha(Path(__file__)), 'protected_hashes': protected,
              'prior_model_exposure': True, 'human_attestation': False,
              'scope': 'Supplemental references for previously unannotated changed frames; v3/v4 frozen before this review.'}
    write(OUT/'freeze.json', frozen)
    packages = {}
    for label, original, dataset, indices in SPECS:
        data = QA/f'arm-validation-{original}'
        target = ROOT/SUPPLEMENTAL_DATASETS[dataset]['directory']
        comparison = ROOT/SUPPLEMENTAL_DATASETS[dataset]['comparison']
        target.mkdir(); comparison.mkdir()
        original_seed = read(data/'ai-reference.json')
        original_run = read(data/'result.json')
        seed = copy.deepcopy(original_seed)
        seed.update(dataset_id=dataset, kind='ai', human_attestation=False,
                    created_at=frozen['created_at'], prior_model_exposure=True,
                    parent_dataset_id=original, frames=[])
        seed['selection'] = {
            'method': 'All remaining v4-changed frames without prior reference annotations',
            'sample_indices': indices,
            'description': f'v4 补充复核 {label}：仅本次新增 {len(indices)} 帧，原 15 帧复核记录独立保留。先核对 AI 参考，再比较冻结的 v3/v4；这是查看候选结果后补选的样本。',
            'evaluation_scope': '查看候选结果后补充的同片参考，非独立测试；两版采用同一份保存的参考。AI 参考在本人确认前仅供暂定比较。',
        }
        shutil.copy2(data/'video.mp4', target/'video.mp4')
        assert sha(target/'video.mp4') == seed['source_sha256']
        source_times = read(data/'source-timing.json')['source_presentation_times']
        cap = cv2.VideoCapture(str(target/'video.mp4'))
        decoded = []
        index = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if index in indices:
                assert abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-original_run['frames'][index]['t']) < .001
                raw = Image.open(OUT/'raw'/label/f'frame-{index:03d}.png').convert('RGB')
                assert raw.tobytes() == cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
                raw.save(target/f'frame-{index:03d}.png')
                decoded.append(index)
            index += 1
        cap.release()
        assert decoded == indices and index == seed['video']['frame_count']
        assert [f['index'] for f in references[label]] == indices
        for ref in references[label]:
            i = ref['index']
            seed['frames'].append({
                'index': i, 't': original_run['frames'][i]['t'], 'source_t': source_times[i],
                'confirmed': False, 'note': ref['note'],
                'joints': {j: {'status': 'visible', 'xy': xy, 'uncertainty_px': radius}
                           for j, xy, radius in zip(JOINTS, ref['points'], ref['radii'])},
            })
        validate_frames(seed['frames'], seed)
        write(target/'ai-reference.json', seed)
        write(target/'freeze.json', {**frozen, 'parent_dataset_id': original,
                                   'parent_review_sha256': sha(data/'review.json'),
                                   'candidate_v3_sha256': sha(V3/label/'result.json'),
                                   'candidate_v4_sha256': sha(V4/label/'result.json')})
        baseline = copy.deepcopy(read(V3/label/'result.json'))
        baseline.update(schema='motion-arm-validation-candidate-v1', dataset_id=dataset,
                        source_sha256=seed['source_sha256'], ai_reference_sha256=sha(target/'ai-reference.json'),
                        model='Heavy IMAGE · 稳定候选 v3', model_sha256=original_run['model_sha256'],
                        candidate_run_sha256=sha(V3/label/'result.json'))
        # Use the Heavy model identity, not the original Full run's identity.
        baseline['model_sha256'] = read(QA/f'arm-validation-{original.replace("-v1", "-heavy-v1")}'/'result.json')['model_sha256']
        write(target/'result.json', baseline)
        v4 = copy.deepcopy(read(V4/label/'result.json'))
        write(comparison/'diagnostic-input.json', {
            'source_candidate_v3': str((V3/label/'result.json').relative_to(ROOT)),
            'source_candidate_v3_sha256': sha(V3/label/'result.json'),
            'source_candidate_v4': str((V4/label/'result.json').relative_to(ROOT)),
            'source_candidate_v4_sha256': sha(V4/label/'result.json'),
            'candidate_frames_reused_without_changes': True,
        })
        v4.update(schema='motion-arm-heavy-comparison-v1', dataset_id=dataset,
                  source_sha256=seed['source_sha256'], baseline_run_sha256=sha(target/'result.json'),
                  ai_reference_sha256=sha(target/'ai-reference.json'),
                  model='Heavy IMAGE · 稳定候选 v4', model_sha256=baseline['model_sha256'],
                  evaluation_scope=seed['selection']['evaluation_scope'],
                  candidate_run_sha256=sha(V4/label/'result.json'),
                  measurement_approved=False, production_promoted=False)
        write(comparison/'result.json', v4)
        for folder in (target, comparison):
            write(folder/'receipt.json', {'assets': {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
        state = load_state(dataset)
        assert state['kind'] == 'ai' and state['summary']['confirmed'] == 0
        assert state['comparison_labels'] == {'baseline': '稳定候选 v3', 'comparison': '稳定候选 v4'}
        assert baseline['frames'] == read(V3/label/'result.json')['frames']
        assert v4['frames'] == read(V4/label/'result.json')['frames']
        write(OUT/f'{label}-state-ai.json', state)
        packages[label] = {'dataset_id': dataset, 'indices': indices, 'revision': state['revision'],
                           'confirmed': 0, 'kind': 'ai', 'raw_frame_timestamps_verified': True,
                           'v3_frames_unchanged': True, 'v4_frames_unchanged': True}
        # Only AI reference points are drawn, never model landmarks.
        font = ImageFont.truetype('C:/Windows/Fonts/msyh.ttc', 18)
        for f in seed['frames']:
            raw = Image.open(target/f"frame-{f['index']:03d}.png").convert('RGB')
            crop = tuple(seed['crop']); im = raw.crop(crop); draw = ImageDraw.Draw(im)
            points = [(f['joints'][j]['xy'][0]-crop[0], f['joints'][j]['xy'][1]-crop[1]) for j in JOINTS]
            draw.line(points, fill='white', width=2)
            for name, (x, y), radius, color in zip(('肩','肘','腕'), points, references[label][indices.index(f['index'])]['radii'], ('#82d9fa','#ffbd64','#de9df6')):
                draw.line((x-6,y,x+6,y),fill=color,width=2);draw.line((x,y-6,x,y+6),fill=color,width=2)
                draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=1)
                draw.text((x+9,y-25),name,font=font,fill=color)
            im.save(OUT/f"{label}-ai-{f['index']:03d}.png")
    for path, expected in protected.items():
        assert sha(ROOT/path) == expected, path
    write(OUT/'manifest.json', {'packages': packages, 'protected_assets_unchanged': True,
                              'human_review_required': True, 'production_promoted': False})
    print(json.dumps(packages, ensure_ascii=False))


if __name__ == '__main__':
    main()
