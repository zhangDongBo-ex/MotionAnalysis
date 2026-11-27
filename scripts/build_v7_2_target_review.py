"""Build the agreed 20-frame single-target human review packet; never fill answers."""
from pathlib import Path
from datetime import datetime
import json
import shutil
import sys
import zipfile
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_2 import OUT as V72,SOURCE,verify_inputs,read,write,digest,now
from scripts.independent_review import finite_number

OUT=V72/'target-human-review-20'
GROUPS=[dict(id='anazo-shoulder',clip_id='anazo-self-occlusion',joint='11',start=50,end=54,title='1 · 女教练左肩 · 50–54 帧'),
    dict(id='anazo-elbow',clip_id='anazo-self-occlusion',joint='14',start=153,end=160,title='2 · 女教练右肘 · 153–160 帧'),
    dict(id='botong-shoulder-a',clip_id='botong-clear-occlusion',joint='11',start=60,end=63,title='3 · 男教练左肩 · 60–63 帧'),
    dict(id='botong-shoulder-b',clip_id='botong-clear-occlusion',joint='11',start=78,end=80,title='4 · 男教练左肩 · 78–80 帧')]


def validate_labels(data,template):
    for k in ('schema','packet_id','dataset_sha256'):
        if data.get(k)!=template[k]:raise ValueError('Packet identity changed: '+k)
    if data.get('status')!='HUMAN_REVIEWED' or data.get('human_attestation') is not True:raise ValueError('Actual human review required')
    r=data.get('reviewer',{})
    if not isinstance(r.get('name'),str) or not r['name'].strip():raise ValueError('Reviewer name required')
    if r.get('kind') not in ('general','coach') or not isinstance(r.get('qualification'),str) or r.get('qualification_verified') is not False:raise ValueError('Unverified reviewer profile required')
    try:
        date=datetime.fromisoformat(r['reviewed_at'].replace('Z','+00:00'))
        if date.tzinfo is None:raise ValueError('Timezone required')
    except (KeyError,ValueError,TypeError,AttributeError) as exc:raise ValueError('Review timestamp required') from exc
    if len(data.get('frames',[]))!=len(template['frames']):raise ValueError('All queued frames required')
    for row,expected in zip(data['frames'],template['frames']):
        for k in ('key','clip_id','frame_index','t','source_sha256','image_sha256','width','height','target_joint','group_id'):
            if row.get(k)!=expected[k]:raise ValueError('Frame identity changed: '+k)
        if set(row.get('joints',{}))!={expected['target_joint']}:raise ValueError('Only the specified target joint is allowed')
        joint=row['joints'][expected['target_joint']];status=joint.get('status');xy=joint.get('xy');radius=joint.get('uncertainty_px')
        if status not in ('visible','occluded','uncertain','out_of_frame'):raise ValueError('Unreviewed or invalid status')
        if status=='visible':
            if not isinstance(xy,list) or len(xy)!=2 or not all(finite_number(x) for x in xy) or not 0<=xy[0]<expected['width'] or not 0<=xy[1]<expected['height']:raise ValueError('Visible joint requires valid pixel coordinates')
            if radius is not None and (not finite_number(radius) or radius<0):raise ValueError('Invalid uncertainty radius')
        elif xy is not None or radius is not None:raise ValueError('Unobservable points must not contain guessed coordinates')
    return data


def main():
    data=verify_inputs()
    for name in ('receipt.json','export-receipt.json','final-receipt.json'):
        for p,h in read(V72/name)['assets'].items():assert digest(V72/p)==h,p
    OUT.mkdir(exist_ok=False);(OUT/'images').mkdir();(OUT/'clips').mkdir()
    manifest=dict(registered_utc=now(),groups=GROUPS,frame_count=20,joint_count=20,
        source_dataset_sha256=digest(SOURCE/'dataset.json'),v7_2_evaluation_sha256=digest(V72/'evaluation.json'),
        builder_sha256=digest(Path(__file__)),ui_sha256=digest(ROOT/'scripts/target_joint_review.html'),
        selection='Four user-agreed development boundary windows; chosen after model inspection, not a holdout.',
        status='PENDING_HUMAN_REVIEW',model_answers_in_packet=False)
    write(V72/'target-review-20-manifest.json',manifest)
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-2-targets-20',
        dataset_sha256=digest(SOURCE/'dataset.json'),status='DRAFT',human_attestation=False,reviewer_profile_required=True,
        reviewer=dict(name='',reviewed_at='',kind='general',qualification='',qualification_verified=False),frames=[])
    frames={};clips=[]
    for s in data['clips']:
        wanted={i:g for g in GROUPS if g['clip_id']==s['id'] for i in range(g['start'],g['end']+1)}
        source=ROOT/s['path'];assert digest(source)==s['sha256']
        name='clips/'+s['id']+'.mp4';shutil.copyfile(source,OUT/name)
        crop=[550,150,1250,800] if s['id']=='anazo-self-occlusion' else [200,300,700,780]
        clips.append(dict(id=s['id'],title=s['title'],video=name,url=s['url'],fps=s['video']['fps'],source_start=s['source_start'],
            roi=[crop[0]/s['video']['width'],crop[1]/s['video']['height'],crop[2]/s['video']['width'],crop[3]/s['video']['height']],
            conditions='默认显示上半身局部，可切换全画面。左右指运动员自身左右。原片仅帮助确认侧别与动作上下文，不要据相邻帧推测看不清的当帧坐标。'))
        cap=cv2.VideoCapture(str(source));n=0
        while True:
            ok,im=cap.read()
            if not ok:break
            assert abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-s['times'][n])<.0011
            if n in wanted:
                g=wanted[n];image='images/'+s['id']+f'-{n:04d}.png';assert cv2.imwrite(str(OUT/image),im)
                frames[(s['id'],n)]=dict(key=f'{s["id"]}/{n}/{g["joint"]}',clip_id=s['id'],frame_index=n,t=s['times'][n],image=image,
                    source_sha256=s['sha256'],image_sha256=digest(OUT/image),width=s['video']['width'],height=s['video']['height'],
                    target_joint=g['joint'],group_id=g['id'],joints={g['joint']:dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note='')
            n+=1
        cap.release();assert n==s['frame_count']
    template['frames']=[frames[(g['clip_id'],i)] for g in GROUPS for i in range(g['start'],g['end']+1)]
    assert len(template['frames'])==20 and sum(len(f['joints']) for f in template['frames'])==20
    write(OUT/'labels-template.json',template)
    payload=dict(template=template,groups=GROUPS,clips=clips,title='20 帧 · 肩肘恢复边界人工复核',
        notice='每帧只检查指定的一个关节，共 20 点。能可靠定位时点击关节中心；明确被身体或另一肢体挡住选“遮挡”；模糊或无法判断选“不确定”。没有预填模型答案，无需评判动作标准。')
    page=(ROOT/'scripts/target_joint_review.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    (OUT/'使用说明.txt').write_text('20 帧 / 20 个指定关节\n\n打开 index.html；如果使用 ZIP，请先完整解压。无需联网。\n按上方四个分组完成：女教练左肩 5 帧、右肘 8 帧、男教练左肩 4+3 帧。\n左右按运动员自身判断。可见时在大图点击关节中心；肘部不是肘尖，肩部不是衣服外缘。\n明确遮住选遮挡；模糊、残影或判断不准选不确定。不要为了完成进度猜点。\n视频可定位并减速播放，只帮助辨认上下文；真正标注的是上方静态原图。\n随时导出草稿，下次导入继续。完成 20 点后填姓名，勾选本人确认，导出已复核标注。\n把 joint-availability-v7-2-targets-20-human-reviewed.json 发回当前对话。\n本包没有模型点或正确答案。此前已查看对比结果，仍属于开发样本复核，不是盲法独立验证。\n',encoding='utf-8')
    receipt=dict(status='PENDING_HUMAN_REVIEW',frame_count=20,joint_count=20,selection_manifest_sha256=digest(V72/'target-review-20-manifest.json'),
        assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()})
    write(OUT/'receipt.json',receipt)
    archive=V72/'target-human-review-20.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,Path(OUT.name)/p.relative_to(OUT))
    write(V72/'target-review-20-receipt.json',dict(packet_receipt_sha256=digest(OUT/'receipt.json'),archive_sha256=digest(archive),archive_bytes=archive.stat().st_size))
    print(OUT/'index.html');print('20 raw frames / 20 blank target joints; video context included.')


if __name__=='__main__':main()
