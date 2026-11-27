"""Raw-register a new source, then run unchanged V7.4/V7.5.1 without tuning."""
from pathlib import Path
import sys,json,subprocess,shutil,zipfile
from copy import deepcopy
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'data/research-python'))
import cv2
import numpy as np
from scripts.run_independent_validation import read,write,digest,now,reverse_infer
OUT=ROOT/'data/qa/joint-availability-v7-5-1-new-source-v1'


def verify():
    for p,h in read(OUT/'policy-freeze.json')['code_sha256'].items():assert digest(ROOT/p)==h,p
    if (OUT/'dataset.json').exists():
        d=read(OUT/'dataset.json')
        for p,h in d['code_sha256'].items():assert digest(ROOT/p)==h,p
        for s in d['clips']:assert digest(ROOT/s['path'])==s['sha256']
        return d


def prepare():
    from scripts.independent_review import blank_joints
    verify();assert not (OUT/'dataset.json').exists()
    source_id='3O4J5g-bKW4';assert source_id not in read(OUT/'prior-source-ids.json')['ids']
    specs=[dict(id='fitinspires-rear-turn',title='新来源：侧身至背身挥拍',input='3O4J5g-bKW4-first60.mp4',input_source_start=0,start_frame=888,end_frame_exclusive=958,
                roi=[.25,.1,.85,.98],preview_crop=[450,50,1650,1080],fixed_review_frames=[10,35,60]),
           dict(id='fitinspires-front-follow',title='新来源：正面挥拍与随挥',input='3O4J5g-bKW4-300-330.mp4',input_source_start=300,start_frame=1200,end_frame_exclusive=1285,
                roi=[.12,.1,.72,1.0],preview_crop=[150,50,1450,1080],fixed_review_frames=[10,40,75])]
    for s in specs:
        source=OUT/'source'/s['input'];dest=OUT/'clips'/(s['id']+'.mp4');dest.parent.mkdir(exist_ok=True)
        subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(source),'-vf',f'trim=start_frame={s["start_frame"]}:end_frame={s["end_frame_exclusive"]},setpts=PTS-STARTPTS',
            '-fps_mode','passthrough','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],check=True)
        cap=cv2.VideoCapture(str(dest));video=dict(width=int(cap.get(3)),height=int(cap.get(4)),fps=cap.get(5));times=[];diffs=[];last=None
        while True:
            ok,im=cap.read()
            if not ok:break
            times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000,5));gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
            if last is not None:diffs.append(float(np.abs(gray.astype(float)-last).mean()))
            last=gray
        cap.release();assert video['fps']==50 and len(times)==s['end_frame_exclusive']-s['start_frame']
        assert np.allclose(times,np.arange(len(times))/50,atol=1e-5)
        s.update(source_id=source_id,url='https://www.youtube.com/watch?v='+source_id,source_start=s['input_source_start']+s['start_frame']/50,
            path=dest.relative_to(ROOT).as_posix(),input_path=source.relative_to(ROOT).as_posix(),source_input_sha256=digest(source),sha256=digest(dest),video=video,times=times,
            frame_count=len(times),hand='right',anchor=.9,adjacent_pixel_difference_range=[min(diffs),max(diffs)],
            conditions='新视频来源，50 fps 发布时序；两个短段分别处理，未核实拍摄原速，不能据此推断真实运动速度。')
    code=list((ROOT/'backend').glob('*.py'))+list((ROOT/'scripts').glob('joint_*.py'))+list((ROOT/'scripts').glob('elbow_candidate*.py'))
    code += [Path(__file__),ROOT/'scripts/run_independent_validation.py',ROOT/'scripts/run_elbow_candidate_experiment.py',ROOT/'scripts/human_review.html',ROOT/'models/rtmw-x-384.onnx',ROOT/'models/pose_landmarker_heavy.task']
    write(OUT/'dataset.json',dict(id=OUT.name,registered_utc=now(),clips=specs,source_is_new=True,prior_ids_sha256=digest(OUT/'prior-source-ids.json'),
        code_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in code},ort_runtime=dict(intra_op_threads=4,inter_op_threads=1,device='cpu'),
        registration='Raw-only selection and six fixed review frames before inference. Two snippets of one new source, not two independent sources.',
        download_transcoding='ffmpeg section download re-encoded H.264 CRF23, then frame trim CRF18; no requested frame-rate conversion; native camera cadence unverified.',
        scope='Transfer check with frozen rules; false-hide/false-release accuracy requires actual human labels. No tuning or production promotion.'))
    packet=OUT/'human-review';packet.mkdir();(packet/'images').mkdir();(packet/'clips').mkdir()
    template=dict(schema='motion-human-review-v1',packet_id='joint-availability-v7-5-1-new-source-6',dataset_sha256=digest(OUT/'dataset.json'),status='DRAFT',human_attestation=False,
        reviewer_profile_required=True,reviewer=dict(name='',kind='general',qualification='',qualification_verified=False,reviewed_at=''),frames=[])
    clips=[]
    for s in specs:
        cid=s['id'];name='clips/'+cid+'.mp4';shutil.copyfile(ROOT/s['path'],packet/name)
        clips.append(dict(id=cid,title=s['title'],url=s['url'],video=name,fps=50,roi=s['roi'],conditions=s['conditions'],source_start=s['source_start']))
        cap=cv2.VideoCapture(str(ROOT/s['path']))
        for i,t in enumerate(s['times']):
            ok,im=cap.read();assert ok
            if i in s['fixed_review_frames']:
                image=f'images/{cid}-{i:04d}.png';assert cv2.imwrite(str(packet/image),im)
                template['frames'].append(dict(key=f'{cid}/{i}',clip_id=cid,frame_index=i,t=t,image=image,source_sha256=s['sha256'],image_sha256=digest(packet/image),
                    width=1920,height=1080,joints=blank_joints(),phase='uncertain',note=''))
        cap.release()
    assert len(template['frames'])==6
    write(packet/'labels-template.json',template)
    payload=dict(template=template,clips=clips,title='新视频 · 6 帧肩肘腕复核',notice='6 张原图、每帧双侧肩肘腕，共 36 点。选帧早于模型推理；只显示原图。能可靠定位就点击中心，明确被挡住选遮挡，看不清选不确定，不猜点。')
    (packet/'index.html').write_text((ROOT/'scripts/human_review.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',json.dumps(payload,ensure_ascii=False).replace('<','\\u003c')),encoding='utf-8')
    (packet/'使用说明.txt').write_text('打开 index.html，共 6 帧，每帧双侧肩肘腕 6 点，共 36 点。\n按运动员自身左右。能可靠定位点击关节中心，明确遮挡选遮挡，无法确定选不确定。\n不要根据邻帧猜点。填写姓名、勾选本人确认，导出已复核标注。\n将 joint-availability-v7-5-1-new-source-6-human-reviewed.json 发回。\n本包固定帧在模型运行前选择，没有模型答案。\n',encoding='utf-8')
    write(packet/'receipt.json',dict(status='PENDING_HUMAN_REVIEW',created_before_model_inference=True,assets={p.relative_to(packet).as_posix():digest(p) for p in packet.rglob('*') if p.is_file()}))
    with zipfile.ZipFile(OUT/'human-review-6.zip','x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in packet.rglob('*'):
            if p.is_file():z.write(p,Path('human-review')/p.relative_to(packet))
    write(OUT/'registration-receipt.json',dict(registered_utc=now(),dataset_sha256=digest(OUT/'dataset.json'),packet_receipt_sha256=digest(packet/'receipt.json'),zip_sha256=digest(OUT/'human-review-6.zip')))
    print('Registered raw-only new source:',[(s['id'],s['frame_count']) for s in specs],flush=True)


def run():
    from backend.pose import infer_video
    from backend.metrics import measure
    from backend.refinement import refine_elbows
    from backend.wrist_refinement import refine_wrist_identity
    from backend.wrist_observation import refine_observed_wrists
    from scripts.elbow_candidate_policy import select_candidates
    from scripts.elbow_candidate_temporal_v4 import fuse_candidates as fuse4
    from scripts.elbow_candidate_segmented_v5 import fuse_candidates as fuse5
    from scripts.run_elbow_candidate_experiment import quality
    from scripts.joint_availability_v7_4 import annotate as gate4
    from scripts.joint_availability_v7_5_1 import annotate as gate5
    from scripts.joint_review_stability_v7_1 import available_runs,is_short
    from rtmlib import RTMPose
    import onnxruntime as ort
    data=verify();assert not (OUT/'run.json').exists()
    registration=read(OUT/'registration-receipt.json');assert digest(OUT/'dataset.json')==registration['dataset_sha256']
    for p,h in read(OUT/'human-review/receipt.json')['assets'].items():assert digest(OUT/'human-review'/p)==h,p
    report=dict(status='RUNNING',started_utc=now(),dataset_sha256=digest(OUT/'dataset.json'),clips=[],human_accuracy=None,production_promoted=False)
    write(OUT/'run.json',report)
    session_class=ort.InferenceSession
    def limited_session(*args,**kwargs):
        opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.inter_op_num_threads=1;opts.log_severity_level=3
        return session_class(*args,**kwargs,sess_options=opts)
    with patch.object(ort,'InferenceSession',limited_session):
        detector=RTMPose(str(ROOT/'models/rtmw-x-384.onnx'),model_input_size=(288,384),backend='onnxruntime',device='cpu',to_openpose=False)
    permutation=list(range(133))
    for a,b in [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,20),(18,21),(19,22)]+[(91+i,112+i) for i in range(21)]:permutation[a],permutation[b]=permutation[b],permutation[a]
    def observations(s,frames,variant):
        cap=cv2.VideoCapture(str(ROOT/s['path']));out=[]
        for f in frames:
            ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f['t'])<.0011
            h,w=im.shape[:2];p=np.asarray(f['landmarks'],float);row=dict(t=f['t'],keypoints=None,scores=None)
            if p.shape==(33,4):
                upper=variant.startswith('upper');q=p[:25] if upper else p;xy=q[:,:2]*[w,h];valid=(q[:,3]>=.6)&np.isfinite(xy).all(axis=1)
                if valid.sum()>=8:
                    lo=np.maximum(xy[valid].min(axis=0),[0,0]);hi=np.minimum(xy[valid].max(axis=0),[w,h])
                    margin=(hi-lo)*(.15 if upper else .05 if variant=='padded' else 0);lo=np.maximum(lo-margin,[0,0]);hi=np.minimum(hi+margin,[w,h]);box=np.r_[lo,hi].tolist()
                    if min(hi-lo)>=50:
                        if 'flipped' in variant:
                            pts,scores=detector(cv2.flip(im,1),bboxes=[[w-1-box[2],box[1],w-1-box[0],box[3]]]);pts[:,:,0]=w-1-pts[:,:,0];pts=pts[:,permutation];scores=scores[:,permutation]
                        else:pts,scores=detector(im,bboxes=[box])
                        row.update(bbox=box,keypoints=pts[0].tolist(),scores=scores[0].tolist())
            out.append(row)
        assert not cap.read()[0];cap.release();return out
    for s in data['clips']:
        cid=s['id'];folder=OUT/'results'/cid;folder.mkdir(parents=True,exist_ok=False);w,h=s['video']['width'],s['video']['height'];clip=dict(start=0,end=s['times'][-1],anchor=s['anchor'])
        def save(name,frames):
            measure(frames,s['video'],clip,'right');write(folder/(name+'.json'),dict(frames=frames));return frames
        print(cid,'forward/reverse',flush=True)
        f,_=infer_video(ROOT/s['path'],s['video'],clip,s['roi'],ROOT/'models/pose_landmarker_heavy.task');assert [x['t'] for x in f]==s['times'];save('baseline',f)
        back=reverse_infer(ROOT/s['path'],s,f);save('backward',back)
        elbow=save('elbow',refine_elbows(f,back,w,h,'right',policy='burst-v2'));identity=save('identity',refine_wrist_identity(elbow,w,h))
        variants=[]
        for v in ['original','padded','flipped']:
            print(cid,v,flush=True);obs=observations(s,elbow,v);write(folder/('rtmw-'+v+'.json'),dict(frames=obs));variants.append(obs)
        candidate=save('candidate',refine_observed_wrists(identity,variants,w,h));q=quality(s)
        v1,_=select_candidates(candidate,variants,w,h,q);v4,_=fuse4(candidate,v1,variants,q,w,h);v5,_=fuse5(candidate,v1,variants,q,v4,w,h)
        write(folder/'coordinate-base-v5.json',dict(frames=v5));write(folder/'pixel-quality.json',q)
        local=[]
        for v in ['upper','upper-flipped']:
            print(cid,v,flush=True);obs=observations(s,v5,v);write(folder/(v+'.json'),dict(frames=obs));local.append(obs)
        cw=int(s['roi'][2]*w)-int(s['roi'][0]*w);a,audit4=gate4(v5,variants,q,back,w,h,cw);b,audit5=gate5(a,variants,q,back,w,h,cw,local,'entry')
        changes=[]
        for i,(x,y) in enumerate(zip(a,b)):
            for k,val in x.items():assert y[k]==val
            for j in range(11,17):
                old=x['joint_review_v7_4'][str(j)];new=y['joint_review_v7_5_1'][str(j)]
                if j>=13:assert old==new
                if old['review_available']!=new['review_available']:changes.append(dict(index=i,joint=j,before=old['review_available'],after=new['review_available']))
        fields={'v7_4':'joint_review_v7_4','v7_5_1':'joint_review_v7_5_1'}
        joints={str(j):{v:dict(runs=available_runs(b,field,j),shown=sum(x[field][str(j)]['review_available'] for x in b),
            transitions=sum(b[i][field][str(j)]['review_available']!=b[i-1][field][str(j)]['review_available'] for i in range(1,len(b))),
            short_runs=sum(is_short(b,a,z) for a,z in available_runs(b,field,j))) for v,field in fields.items()} for j in range(11,17)}
        write(folder/'frames.json',dict(frames=b));write(folder/'audits.json',dict(v7_4=audit4,v7_5_1=audit5))
        report['clips'].append(dict(id=cid,frame_count=len(b),missing_poses=sum(x['landmarks'] is None for x in f),changes=changes,joints=joints,
            coordinates_and_all_previous_fields_unchanged=True,elbow_wrist_outputs_identical=True,human_accuracy=None,false_hide_rate=None))
        write(OUT/'run.json',report)
    verify();report.update(status='COMPLETED_PENDING_HUMAN_REVIEW',finished_utc=now(),no_retuning=True);write(OUT/'run.json',report)
    write(OUT/'run-receipt.json',dict(assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*.json') if 'source' not in p.relative_to(OUT).parts}))
    print(json.dumps(report,ensure_ascii=False),flush=True)


if __name__=='__main__':prepare() if sys.argv[1]=='prepare' else run()
