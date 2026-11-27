"""Package 17 user-requested targets with blank labels and raw temporal context."""
from pathlib import Path
import json
import shutil
import sys
import zipfile
import cv2

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_3 import OUT as V73,SOURCE,verify_inputs,read,write,digest,now
from scripts.build_v7_2_target_review import validate_labels

OUT=V73/'target-human-review-17'
UI=ROOT/'scripts/target_joint_review_v7_3.html'
GROUPS=[
    dict(id='botong-shoulder',clip_id='botong-clear-occlusion',joint='11',start=64,end=77,context_start=62,context_end=80,
        title='1 · 男教练左肩 · 64–77 帧'),
    dict(id='anazo-elbow',clip_id='anazo-self-occlusion',joint='14',start=154,end=156,context_start=152,context_end=158,
        title='2 · 女教练右肘 · 154–156 帧')]


def verify():
    data=verify_inputs()
    for name in ('receipt.json','export-receipt.json','final-receipt.json'):
        for p,h in read(V73/name)['assets'].items():assert digest(V73/p)==h,p
    for p,h in read(V73/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    assert digest(ROOT/'scripts/export_joint_availability_v7_3.py')==read(V73/'export-manifest.json')['exporter_sha256']
    return data


def main():
    data=verify();OUT.mkdir(exist_ok=False);(OUT/'images').mkdir();(OUT/'clips').mkdir()
    manifest=dict(registered_utc=now(),groups=GROUPS,frame_count=17,joint_count=17,context_frame_count=26,
        source_dataset_sha256=digest(SOURCE/'dataset.json'),v7_3_evaluation_sha256=digest(V73/'evaluation.json'),
        builder_sha256=digest(Path(__file__)),ui_sha256=digest(UI),validator_sha256=digest(ROOT/'scripts/build_v7_2_target_review.py'),
        selection='User-requested seen development windows, not held-out or blinded. No model or previous human answers included.',
        prior_annotation_overlap=dict(clip_id='anazo-self-occlusion',joint='14',indices=[154,155,156],
            policy='Repeated review of existing uncertain targets; retain both versions and adjudicate conflicts, never double-count them as new independent targets.'),
        status='PENDING_HUMAN_REVIEW',model_answers_in_packet=False,prior_human_answers_in_packet=False)
    write(V73/'target-review-17-manifest.json',manifest)
    template=dict(schema='motion-target-joint-human-review-v1',packet_id='joint-availability-v7-3-targets-17',
        dataset_sha256=digest(SOURCE/'dataset.json'),status='DRAFT',human_attestation=False,reviewer_profile_required=True,
        reviewer=dict(name='',reviewed_at='',kind='general',qualification='',qualification_verified=False),frames=[])
    frames={};context=[];clips=[];decodes=[]
    for g in GROUPS:
        s=next(s for s in data['clips'] if s['id']==g['clip_id']);cid=s['id'];source=ROOT/s['path']
        assert digest(source)==s['sha256'];name='clips/'+cid+'.mp4';shutil.copyfile(source,OUT/name)
        crop=[550,150,1250,800] if cid=='anazo-self-occlusion' else [200,300,700,780]
        clips.append(dict(id=cid,title=s['title'],video=name,url=s['url'],fps=s['video']['fps'],source_start=s['source_start'],
            roi=[crop[0]/s['video']['width'],crop[1]/s['video']['height'],crop[2]/s['video']['width'],crop[3]/s['video']['height']],
            conditions='左右指运动员自身左右。默认显示上半身局部，可切换全画面。只判断当前指定关节的中心能否可靠定位；衣物轮廓可见不等于关节中心可定位。连续原图和视频仅帮助辨认上下文。'))
        cap=cv2.VideoCapture(str(source));n=0
        while True:
            ok,im=cap.read()
            if not ok:break
            assert n<len(s['times']) and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-s['times'][n])<.0011
            if g['context_start']<=n<=g['context_end']:
                image='images/'+cid+f'-{n:04d}.png';assert cv2.imwrite(str(OUT/image),im)
                sha=digest(OUT/image);target=g['start']<=n<=g['end']
                context.append(dict(clip_id=cid,frame_index=n,t=s['times'][n],group_id=g['id'],image=image,image_sha256=sha,is_target=target))
                if target:
                    frames[(cid,n)]=dict(key=f'{cid}/{n}/{g["joint"]}',clip_id=cid,frame_index=n,t=s['times'][n],image=image,
                        source_sha256=s['sha256'],image_sha256=sha,width=s['video']['width'],height=s['video']['height'],
                        target_joint=g['joint'],group_id=g['id'],joints={g['joint']:dict(status='unreviewed',xy=None,uncertainty_px=None)},phase='uncertain',note='')
            n+=1
        cap.release();assert n==s['frame_count'];assert digest(OUT/name)==s['sha256']
        decodes.append(dict(clip_id=cid,frames=n,byte_identical_video=True))
    template['frames']=[frames[(g['clip_id'],i)] for g in GROUPS for i in range(g['start'],g['end']+1)]
    assert len(template['frames'])==17 and len(context)==26
    assert all(len(f['joints'])==1 and f['joints'][f['target_joint']]==dict(status='unreviewed',xy=None,uncertainty_px=None) for f in template['frames'])
    write(OUT/'labels-template.json',template);write(OUT/'context-frames.json',context)
    payload=dict(template=template,groups=GROUPS,clips=clips,context=context,title='17 帧 · 肩肘边界人工复核',
        notice='男教练左肩 14 帧、女教练右肘 3 帧，共 17 点。请逐帧独立判断：可可靠定位就点击中心；明确被遮住选“遮挡”；模糊或无法确定选“不确定”。没有模型或旧人工答案。允许保留不确定，无需评价动作规范或补标其他关节。')
    page=UI.read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c'))
    (OUT/'index.html').write_text(page,encoding='utf-8')
    (OUT/'使用说明.txt').write_text('''17 帧 / 17 个指定关节

打开 index.html；若使用 ZIP，先完整解压，再打开页面。无需联网。
第一组：男教练左肩 64–77 帧，共 14 点。
第二组：女教练右肘 154–156 帧，共 3 点。
左右指运动员自身左右。帧号沿用之前报告，从 0 开始，不是网页中的第几个任务。

能可靠定位：在大图点击关节中心。肩部是上臂与躯干连接处的中心；肘部是上臂与前臂连接中心，不是肘尖或衣服边缘。
明确被躯干或另一肢体遮住：选“遮挡”。
模糊、残影、衣物遮住轮廓或无法确定：选“不确定”，不要猜点。
目标在画面之外：选“出画”。
动作阶段、定位半径和备注可不填。

逐帧完成；可用方向键、分组选择和“下一个未完成”。
连续原图：男教练 62–80 帧、女教练 152–158 帧，仅作上下文；点击缩略图可看全分辨率。
完整原片可定位和慢放，但正在标注的是大图的那一帧，不要从邻帧推测当帧看不清的点。
没有预填模型点、旧人工点或正确答案；重复复核也允许继续“不确定”。

随时导出草稿，下次导入继续。不要导入之前 20 帧包的 JSON，它属于另一复核包。
处理完 17 点后，填写实际复核者姓名，勾选本人确认，点击“导出已复核标注”。
将 joint-availability-v7-3-targets-17-human-reviewed.json 发回当前对话。
只需返回 JSON，图片与视频不必回传。

目的：结合本次人工结果，检查肩部是否过度隐藏、右肘是否恢复过早。这里不提示每帧模型的决定。
这仍是已查看过模型结果的开发样本复核，不属于盲法独立验证。
右肘 154–156 帧为重复复核，旧标签保留；后续按同一目标核对差异，不重复计为新增独立标注。
''',encoding='utf-8')
    write(OUT/'validation.json',dict(status='PASS',frame_count=17,joint_count=17,context_frame_count=26,
        blank_targets=True,model_answers_in_packet=False,prior_human_answers_in_packet=False,source_decodes=decodes))
    verify()
    assert digest(UI)==manifest['ui_sha256'] and digest(Path(__file__))==manifest['builder_sha256']
    write(OUT/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',frame_count=17,joint_count=17,
        selection_manifest_sha256=digest(V73/'target-review-17-manifest.json'),assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}))
    archive=V73/'target-human-review-17.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,Path(OUT.name)/p.relative_to(OUT))
    with zipfile.ZipFile(archive,'r') as z:
        assert z.testzip() is None
    write(V73/'target-review-17-receipt.json',dict(packet_receipt_sha256=digest(OUT/'receipt.json'),archive_sha256=digest(archive),archive_bytes=archive.stat().st_size))
    print(OUT/'index.html');print('17 blank targets / 26 raw context frames / 2 byte-identical source clips.')


if __name__=='__main__':main()
