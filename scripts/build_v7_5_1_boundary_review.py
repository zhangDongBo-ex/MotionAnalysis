"""Four blank shoulder targets for human boundary consistency review."""
from pathlib import Path
import sys,json,shutil,zipfile
import cv2
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_5_1 import OUT as V751,verify,read,write,digest,now,SOURCE
OUT=V751/'boundary-human-review-4'
UI=ROOT/'scripts/target_joint_review_v7_3.html'


def main():
    data=verify()
    for n in ('receipt.json','export-receipt.json','final-receipt.json'):
        for p,h in read(V751/n)['assets'].items():assert digest(V751/p)==h,p
    s=next(s for s in data['clips'] if s['id']=='botong-clear-occlusion');cid=s['id']
    OUT.mkdir(exist_ok=False);(OUT/'images').mkdir();(OUT/'clips').mkdir()
    groups=[dict(id='shoulder-boundary',clip_id=cid,joint='11',start=76,end=79,title='男教练左肩 · 76–79 帧')]
    manifest=dict(registered_utc=now(),builder_sha256=digest(Path(__file__)),ui_sha256=digest(UI),
        frozen_evaluation_sha256=digest(V751/'entry/evaluation.json'),source_sha256=s['sha256'],groups=groups,
        targets=[76,77,78,79],context=list(range(74,82)),
        purpose='Re-review boundary consistency. Preserve prior human labels; conflicting definite labels require adjudication. No double counting.',
        labels_prefilled=False,model_answers_in_packet=False)
    write(V751/'boundary-review-4-manifest.json',manifest)
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-5-1-boundary-4',dataset_sha256=digest(SOURCE/'dataset.json'),
        status='DRAFT',human_attestation=False,reviewer_profile_required=True,
        reviewer=dict(name='',reviewed_at='',kind='general',qualification='',qualification_verified=False),frames=[])
    cap=cv2.VideoCapture(str(ROOT/s['path']));context=[];n=0
    while True:
        ok,im=cap.read()
        if not ok:break
        if n in range(74,82):
            name=f'images/{cid}-{n:04d}.png';assert cv2.imwrite(str(OUT/name),im);sha=digest(OUT/name)
            context.append(dict(clip_id=cid,frame_index=n,t=s['times'][n],group_id='shoulder-boundary',image=name,image_sha256=sha,is_target=n in range(76,80)))
            if n in range(76,80):template['frames'].append(dict(key=f'{cid}/{n}/11',clip_id=cid,frame_index=n,t=s['times'][n],image=name,
                source_sha256=s['sha256'],image_sha256=sha,width=s['video']['width'],height=s['video']['height'],target_joint='11',group_id='shoulder-boundary',
                joints={'11':dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note=''))
        n+=1
    cap.release();assert n==132 and len(template['frames'])==4 and len(context)==8
    video='clips/'+cid+'.mp4';shutil.copyfile(ROOT/s['path'],OUT/video);assert digest(OUT/video)==s['sha256']
    clips=[dict(id=cid,title=s['title'],video=video,url=s['url'],fps=s['video']['fps'],source_start=s['source_start'],
        roi=[200/1920,300/1080,700/1920,780/1080],conditions='仅复核运动员自身左肩。连续原片与 74–81 帧只作上下文；不要用相邻帧推测当帧看不清的中心。')]
    payload=dict(template=template,groups=groups,clips=clips,context=context,title='4 帧 · 左肩边界一致性复核',
        notice='请使用同一判断标准复核 76–79 帧，不要求某一帧必须可见或遮挡。能可靠定位中心就点击；明确被挡住选遮挡；模糊或无法确定选不确定。旧标注与模型决定未展示。')
    (OUT/'index.html').write_text(UI.read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    write(OUT/'labels-template.json',template);write(OUT/'context-frames.json',context)
    (OUT/'使用说明.txt').write_text('打开 index.html。共 4 帧，只复核男教练自身左肩中心。\n请统一判断标准，不参考或迎合旧答案；衣服边缘不等于关节中心。\n能可靠定位就点击，明确被挡住选遮挡，看不清选不确定。\n74–81 帧和完整视频仅作上下文，模型答案和旧标注均未预填。\n完成后填姓名、勾选确认、导出已复核标注，将 joint-availability-v7-5-1-boundary-4-human-reviewed.json 发回。\n旧标注仍保留；本包为重复复核，不增加独立样本数。\n',encoding='utf-8')
    write(OUT/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',selection_manifest_sha256=digest(V751/'boundary-review-4-manifest.json'),assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}))
    archive=V751/'boundary-human-review-4.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,Path(OUT.name)/p.relative_to(OUT))
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    write(V751/'boundary-review-4-receipt.json',dict(archive_sha256=digest(archive),packet_receipt_sha256=digest(OUT/'receipt.json')))
    print(OUT/'index.html')


if __name__=='__main__':main()
