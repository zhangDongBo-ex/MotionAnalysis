"""Self-contained 22-frame raw-only packet: all modified frames and their boundaries."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import DATASET, FREEZE, OUT, digest, read, write, verify_hashes
from scripts.independent_review import blank_joints, review_indices


def select_frames(template, run):
    """Select actual modified frames and immediate neighbors, without AI suggestions."""
    wanted = set()
    for result in run['clips']:
        if result['status'] == 'FAILED':
            raise ValueError('A failed run needs a separate review plan')
        for i in review_indices([], result['changed_frames'], result['frame_count']):
            wanted.add((result['id'], i))
    selected = [deepcopy(f) for f in template['frames'] if (f['clip_id'], f['frame_index']) in wanted]
    if len(selected) != len(wanted):
        raise ValueError('Original raw review packet is missing a selected frame')
    for frame in selected:
        frame.update(joints=blank_joints(), phase='uncertain', note='')
    return selected


def main():
    original = OUT/'human-review'
    receipt, dataset, run = read(OUT/'review-receipt.json'), read(DATASET), read(OUT/'run.json')
    verify_hashes(read(FREEZE))
    if receipt['dataset_sha256'] != digest(DATASET) or run['dataset_sha256'] != digest(DATASET):
        raise ValueError('Dataset changed')
    if digest(original/'labels-template.json') != receipt['template_sha256'] or digest(original/'index.html') != receipt['html_sha256']:
        raise ValueError('Original blind packet changed')
    template = read(original/'labels-template.json')
    rows = select_frames(template, run)
    if len(rows) != 22:
        raise ValueError('This registered packet must contain exactly 22 frames')
    template.update(packet_id='independent-v1-critical-22', frames=rows, reviewer_profile_required=True,
                    status='DRAFT', human_attestation=False,
                    reviewer={'name':'','reviewed_at':'','kind':'general','qualification':'','qualification_verified':False})
    destination = OUT/'human-review-22'
    destination.mkdir(exist_ok=False)
    (destination/'images').mkdir()
    (destination/'clips').mkdir()
    for frame in rows:
        source = original/frame['image']
        if digest(source) != frame['image_sha256']:
            raise ValueError('Raw image changed')
        shutil.copyfile(source, destination/frame['image'])
    descriptions = {
        'exercises-60':'侧前方全身教学片段，共 16 个待标帧。画面有标题及快速挥拍拖影；看不清请标不确定。',
        'famly-50':'远景教学片段，共 6 个待标帧。人物较小、靠近右侧边缘；不要凭人体比例猜测关节位置。'}
    clips = []
    for spec in dataset['clips']:
        if not any(r['clip_id']==spec['id'] for r in rows):
            continue
        video_name = f'clips/{spec["id"]}.mp4'
        if digest(ROOT/spec['path']) != spec['sha256']:
            raise ValueError('Registered video changed')
        shutil.copyfile(ROOT/spec['path'], destination/video_name)
        clips.append({'id':spec['id'], 'title':spec['title'], 'url':spec['url'], 'video':video_name,
                      'fps':spec['video']['fps'], 'roi':spec['roi'], 'category':spec['category'],
                      'conditions':descriptions[spec['id']], 'source_start':spec['source_range_seconds'][0]})
    write(destination/'labels-template.json', template)
    payload = {'template':template, 'clips':clips, 'title':'22 帧 · 肩肘腕精简标注',
               'notice':'共 22 帧、132 个双侧肩肘腕位置。可分批保存草稿。不确定的点无需猜填；动作阶段可留“未确定”。本包用于局部定位比较，不是动作规范评分。'}
    page = (ROOT/'scripts/human_review.html').read_text(encoding='utf-8').replace(
        '__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (destination/'index.html').write_text(page,encoding='utf-8')
    (destination/'开始前请读.txt').write_text(
        '22 帧精简标注包\n\n'
        '1. 在 Chrome 或 Edge 中打开 index.html。解压后再打开；不要单独移动 HTML 文件。\n'
        '2. 每帧依次选择左肩、右肩、左肘、右肘、左腕、右腕，在原图上点击对应位置。左右按运动员自身判断。\n'
        '3. 看不清的点请选择 遮挡／出画／不确定，不要根据前后帧或人体比例猜坐标。\n'
        '4. 可先做侧前方 16 帧，再做远景 6 帧；随时“导出草稿”，下次使用“导入已有标注”继续。\n'
        '5. 填实际姓名和本次身份。普通人工标注即可；教练身份及资质只是本人声明，系统不自动认证。\n'
        '6. 完成 132 个关节状态后，勾选人工确认，点击“导出已复核标注”。把导出的 JSON 文件交回当前对话。\n\n'
        '动作阶段和备注可选；仅有图像坐标不能证明动作规范或人体力学安全。\n'
        '原片上下文可辅助辨认身体侧别，但被遮挡的当帧坐标仍应留空。\n'
        '浏览器备份不能代替导出文件。建议每完成几帧就导出一次草稿。\n'
        '本包不含模型答案或 AI 初审意见；如果此前看过答案，建议在备注中说明。\n',encoding='utf-8')
    record = {'dataset_sha256':digest(DATASET),'template_sha256':digest(destination/'labels-template.json'),
              'html_sha256':digest(destination/'index.html'), 'parent_template_sha256':receipt['template_sha256'],
              'packet_id':template['packet_id'],'frame_count':22,'joint_count':132,
              'reference_status':'PENDING_HUMAN_REVIEW',
              'frame_indices':{c['id']:[r['frame_index'] for r in rows if r['clip_id']==c['id']] for c in clips}}
    write(destination/'receipt.json',record)
    archive = OUT/'human-review-22.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as package:
        for path in sorted(destination.rglob('*')):
            if path.is_file():
                package.write(path,Path('human-review-22')/path.relative_to(destination))
    write(OUT/'compact-review-receipt.json', {**record,'archive_sha256':digest(archive),'archive_bytes':archive.stat().st_size})
    print(json.dumps({'packet':str(destination/'index.html'),'zip':str(archive),
                      'frames':record['frame_indices'],'size_mb':round(archive.stat().st_size/1024**2,1)},ensure_ascii=False))


if __name__=='__main__':
    main()
