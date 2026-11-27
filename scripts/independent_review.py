"""Blind raw-image review packets and strict, human-gated paired evaluation."""
import argparse
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import DATASET, FREEZE, OUT, digest, read, write, verify_hashes

JOINTS = ('11', '12', '13', '14', '15', '16')
STATUSES = ('visible', 'occluded', 'out_of_frame', 'uncertain')


def review_indices(fixed, changed, count):
    selected = set(fixed)
    for i in changed:
        selected.update(j for j in (i-1, i, i+1) if 0 <= j < count)
    if any(type(i) is not int or not 0 <= i < count for i in selected):
        raise ValueError('Invalid review frame')
    return sorted(selected)


def blank_joints():
    return {j: {'status': 'unreviewed', 'xy': None, 'uncertainty_px': None} for j in JOINTS}


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_labels(labels, template):
    """A template, draft, missing reviewer or edited sample identity must fail closed."""
    for key in ('schema', 'packet_id', 'dataset_sha256'):
        if labels.get(key) != template[key]:
            raise ValueError(f'Mismatched {key}')
    if labels.get('status') != 'HUMAN_REVIEWED' or labels.get('human_attestation') is not True:
        raise ValueError('Actual human review and explicit attestation required')
    reviewer = labels.get('reviewer', {})
    if not isinstance(reviewer.get('name'), str) or not reviewer['name'].strip():
        raise ValueError('Reviewer name required')
    if template.get('reviewer_profile_required'):
        if reviewer.get('kind') not in ('general', 'coach'):
            raise ValueError('Reviewer role required')
        if not isinstance(reviewer.get('qualification'), str):
            raise ValueError('Qualification must be a self-reported text field')
        if reviewer.get('qualification_verified') is not False:
            raise ValueError('This packet cannot certify coach qualifications')
    try:
        date = datetime.fromisoformat(reviewer['reviewed_at'].replace('Z', '+00:00'))
        if date.tzinfo is None:
            raise ValueError('Timezone required')
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ValueError('Reviewer timestamp with timezone required') from exc
    if len(labels.get('frames', [])) != len(template['frames']):
        raise ValueError('Every queued frame must be reviewed, including invisible joints')
    for row, expected in zip(labels['frames'], template['frames']):
        for key in ('key', 'clip_id', 'frame_index', 't', 'source_sha256', 'image_sha256', 'width', 'height'):
            if row.get(key) != expected[key]:
                raise ValueError(f'Frame/source identity changed: {key}')
        if set(row.get('joints', {})) != set(JOINTS):
            raise ValueError('Both shoulders, elbows and wrists required')
        for joint in row['joints'].values():
            state, xy, radius = joint.get('status'), joint.get('xy'), joint.get('uncertainty_px')
            if state not in STATUSES:
                raise ValueError('Unreviewed joint remains')
            if state == 'visible':
                if not isinstance(xy, list) or len(xy) != 2 or not all(finite_number(x) for x in xy):
                    raise ValueError('Visible joint requires finite pixel coordinates')
                if not (0 <= xy[0] < expected['width'] and 0 <= xy[1] < expected['height']):
                    raise ValueError('Joint outside source image')
                if radius is not None and (not finite_number(radius) or radius < 0):
                    raise ValueError('Invalid uncertainty radius')
            elif xy is not None or radius is not None:
                raise ValueError('Unobservable joint must not contain guessed coordinates')
    return labels


def build():
    import cv2
    import json
    dataset, run = read(DATASET), read(OUT/'run.json')
    verify_hashes(read(FREEZE))
    if run['status'] == 'RUNNING' or run['dataset_sha256'] != digest(DATASET):
        raise ValueError('Completed run of the registered dataset required')
    packet = OUT/'human-review'
    packet.mkdir(parents=True, exist_ok=False)
    (packet/'images').mkdir()
    (packet/'clips').mkdir()
    template = {'schema': 'motion-human-review-v1', 'packet_id': dataset['id'],
                'dataset_sha256': digest(DATASET), 'status': 'DRAFT', 'human_attestation': False,
                'reviewer': {'name': '', 'reviewed_at': ''}, 'frames': []}
    clips, sampling = [], []
    for spec in dataset['clips']:
        source = ROOT/spec['path']
        if digest(source) != spec['sha256']:
            raise ValueError('Registered source changed')
        summary = next(r for r in run['clips'] if r['id'] == spec['id'])
        changed = summary.get('changed_frames', [])
        indices = review_indices(spec['fixed_review_frames'], changed, spec['frame_count'])
        video_name = f'clips/{spec["id"]}.mp4'
        shutil.copyfile(source, packet/video_name)
        clips.append({'id': spec['id'], 'title': spec['title'], 'url': spec['url'],
                      'video': video_name, 'fps': spec['video']['fps'], 'roi': spec['roi'],
                      'category': spec['category'], 'conditions': spec['conditions'],
                      'source_start': spec['source_range_seconds'][0]})
        sampling.append({'id': spec['id'], 'fixed_frames': spec['fixed_review_frames'],
                         'changed_frames': changed, 'review_frames': indices,
                         'run_status': summary['status']})
        cap = cv2.VideoCapture(str(source))
        for i in range(spec['frame_count']):
            ok, image = cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-spec['times'][i]) > .0001:
                raise ValueError('Raw-image exact alignment failed')
            if i not in indices:
                continue
            name = f'images/{spec["id"]}-{i:04d}.png'
            if not cv2.imwrite(str(packet/name), image):
                raise ValueError('Failed to save raw image')
            template['frames'].append({'key': f'{spec["id"]}/{i}', 'clip_id': spec['id'],
                'frame_index': i, 't': spec['times'][i], 'image': name,
                'source_sha256': spec['sha256'], 'image_sha256': digest(packet/name),
                'width': spec['video']['width'], 'height': spec['video']['height'],
                'joints': blank_joints(), 'phase': 'uncertain', 'note': ''})
        cap.release()
    write(packet/'labels-template.json', template)
    payload = json.dumps({'template': template, 'clips': clips}, ensure_ascii=False).replace('<', '\\u003c')
    page = (ROOT/'scripts/human_review.html').read_text(encoding='utf-8').replace('__PACKET_DATA__', payload)
    (packet/'index.html').write_text(page, encoding='utf-8')
    write(OUT/'review-sampling.json', sampling)  # Outside blind packet: contains model-driven selection reasons.
    (packet/'使用说明.txt').write_text(
        '待人工复核包：请双击 index.html。无需上传或联网。\n'
        '只有原始画面和空白标注；左右指运动员自身左右。请结合人物范围、全画面和原片判断。\n'
        '每帧标双侧肩、肘、腕；看不清请选 遮挡/出画/不确定，不要根据邻帧猜坐标。\n'
        '肩标上臂与躯干连接处，肘标关节中心，腕标手与前臂连接处；不标球拍或另一只手。\n'
        '可选填写定位不确定半径（源图像像素）。动作阶段仅作人工备注，不预填击球答案。\n'
        '点击原图后记录源图像像素。自动保存仅为当前浏览器备份，请定期导出草稿。\n'
        '完成全部关节、填姓名并勾选人工确认后，才能导出 HUMAN_REVIEWED 文件。\n'
        '“人工确认”是复核者声明，工具无法证明人员资质；需要本人真实审阅。\n'
        '未完成标注不参与精度结论。发布帧率不代表拍摄帧率或原速；第三段为晚点防守演示。\n', encoding='utf-8')
    write(OUT/'review-receipt.json', {'dataset_sha256': digest(DATASET),
          'template_sha256': digest(packet/'labels-template.json'), 'html_sha256': digest(packet/'index.html'),
          'frame_count': len(template['frames']), 'joint_count': 6*len(template['frames']),
          'reference_status': 'PENDING_HUMAN_REVIEW'})
    print('Blind packet:', packet, len(template['frames']), 'frames', flush=True)


def evaluate(labels_path, output, *, packet_kind='full'):
    import numpy as np
    dataset, run = read(DATASET), read(OUT/'run.json')
    if packet_kind not in ('full', 'compact'):
        raise ValueError('Unknown review packet')
    receipt = read(OUT/('review-receipt.json' if packet_kind=='full' else 'human-review-22/receipt.json'))
    template_path = OUT/('human-review' if packet_kind=='full' else 'human-review-22')/'labels-template.json'
    if digest(DATASET) != receipt['dataset_sha256'] or digest(template_path) != receipt['template_sha256']:
        raise ValueError('Registered dataset or review template changed')
    labels = validate_labels(read(labels_path), read(template_path))
    reviewed_clips = {row['clip_id'] for row in labels['frames']}
    verify_hashes(read(FREEZE))
    points, unavailable = [], defaultdict(int)
    results = {}
    for spec in dataset['clips']:
        if spec['id'] not in reviewed_clips:
            continue
        if digest(ROOT/spec['path']) != spec['sha256']:
            raise ValueError('Registered source changed')
        result = next(r for r in run['clips'] if r['id']==spec['id'])
        if result['status']=='FAILED':
            unavailable[f'{spec["id"]}:pipeline_failed'] += 1
            continue
        folder = OUT/'results'/spec['id']
        for filename in ('baseline.json', 'candidate.json'):
            if digest(folder/filename) != result['artifact_sha256'][filename]:
                raise ValueError('Prediction artifact changed')
        results[spec['id']] = {n: read(folder/f'{n}.json') for n in ('baseline', 'candidate')}
    for row in labels['frames']:
        if row['clip_id'] not in results:
            continue
        pair = results[row['clip_id']]
        for j, label in row['joints'].items():
            if label['status'] != 'visible':
                unavailable[f'{row["clip_id"]}:{j}:human_{label["status"]}'] += 1
                continue
            record = {'clip_id': row['clip_id'], 'frame_index': row['frame_index'], 't': row['t'],
                      'joint': j, 'reference': label['xy'], 'uncertainty_px': label['uncertainty_px']}
            for name, result in pair.items():
                frame = result['frames'][row['frame_index']]
                if frame['t'] != row['t']:
                    raise ValueError('Label/prediction timestamp mismatch')
                landmarks = frame['landmarks']
                xy = np.array(landmarks[int(j)][:2])*[row['width'], row['height']] if landmarks else None
                error = float(np.linalg.norm(xy-label['xy'])) if xy is not None and np.isfinite(xy).all() else None
                record[name+'_error_px'] = error
                record[name+'_confidence'] = landmarks[int(j)][3] if landmarks else None
                if error is None:
                    unavailable[f'{row["clip_id"]}:{j}:{name}_missing'] += 1
            record['delta_px'] = (record['candidate_error_px']-record['baseline_error_px']
                                  if all(record[n+'_error_px'] is not None for n in pair) else None)
            points.append(record)
    groups = []
    for spec in dataset['clips']:
        if spec['id'] not in reviewed_clips:
            continue
        for j in JOINTS:
            rows = [p for p in points if p['clip_id']==spec['id'] and p['joint']==j]
            paired = [p for p in rows if p['delta_px'] is not None]
            group = {'clip_id': spec['id'], 'joint': j, 'visible_reference_points': len(rows),
                     'paired_points': len(paired), 'worse_points': sum(p['delta_px']>0 for p in paired)}
            for name in ('baseline', 'candidate'):
                values = [p[name+'_error_px'] for p in paired]
                group[name] = {'mean_px': float(np.mean(values)), 'p95_px': float(np.percentile(values,95)),
                               'max_px': max(values)} if values else None
            groups.append(group)
    # Adjacent annotated frames expose entry/exit vector errors; never bridge annotation gaps.
    boundary_steps = []
    by_key = {(p['clip_id'],p['frame_index'],p['joint']):p for p in points}
    for p in points:
        prev = by_key.get((p['clip_id'],p['frame_index']-1,p['joint']))
        if prev is None:
            continue
        pair = results[p['clip_id']]
        j, index = int(p['joint']), p['frame_index']
        a, b = pair['baseline']['frames'], pair['candidate']['frames']
        if any(f['landmarks'] is None for f in (a[index-1],a[index],b[index-1],b[index])):
            continue
        changed_before = a[index-1]['landmarks'][j][:2] != b[index-1]['landmarks'][j][:2]
        changed_after = a[index]['landmarks'][j][:2] != b[index]['landmarks'][j][:2]
        if changed_before == changed_after:
            continue
        gt = np.array(p['reference'])-prev['reference']
        step = {'clip_id':p['clip_id'],'joint':p['joint'],'from_frame':index-1,'to_frame':index,
                'kind':'entry' if changed_after else 'exit'}
        for name,result in pair.items():
            frames,video=result['frames'],result['video']
            predicted=(np.array(frames[index]['landmarks'][j][:2])-frames[index-1]['landmarks'][j][:2])*[video['width'],video['height']]
            step[name+'_vector_error_px']=float(np.linalg.norm(predicted-gt))
        boundary_steps.append(step)
    write(output, {'status': 'HUMAN_LABELS_EVALUATED', 'promotion': 'NOT_AUTOMATIC',
        'packet_id': labels['packet_id'], 'reviewed_frame_count': len(labels['frames']),
        'sampling_scope': 'Selected review frames only; not full-clip or population accuracy',
        'reviewer': labels['reviewer'], 'labels_sha256': digest(labels_path), 'dataset_sha256': digest(DATASET),
        'notice': 'Diagnostic image-plane error on reviewed samples, not technique correctness. No automatic promotion. Source selection and sparse labels limit generalization; finite low-confidence predictions retained with confidence reported.',
        'per_clip_joint': groups, 'unavailable': dict(unavailable), 'points': points,
        'entry_exit_steps': boundary_steps})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('build')
    ev = sub.add_parser('evaluate')
    ev.add_argument('labels', type=Path)
    ev.add_argument('output', type=Path)
    ev.add_argument('--packet', choices=['full', 'compact'], default='full')
    args = parser.parse_args()
    build() if args.command=='build' else evaluate(args.labels, args.output, packet_kind=args.packet)
