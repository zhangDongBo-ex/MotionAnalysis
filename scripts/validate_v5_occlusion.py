"""Raw-selected new-source challenge set. Reuse frozen V5 inference, without tuning."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_independent_v5 as runner
from scripts.run_independent_validation import read, write, digest, now

OUT = ROOT / 'data/qa/independent-v5-occlusion-v1'
DATASET = OUT / 'dataset.json'


def configure():
    runner.OUT, runner.DATASET = OUT, DATASET


def verify():
    configure()
    data = runner.verify()
    if data:
        assert digest(OUT/'raw-selection.json') == data['selection_sha256']
        for s in data['clips']:
            assert digest(ROOT/s['input']) == s['source_input_sha256']
            assert digest(ROOT/s['info']) == s['source_info_sha256']
        reg = read(OUT/'registration-receipt.json')
        assert digest(DATASET) == reg['dataset_sha256']
        for path, sha in reg['blind_packet_sha256'].items():
            assert digest(OUT/'human-review'/path) == sha
    return data


def prepare():
    import cv2
    import numpy as np
    from scripts.independent_review import blank_joints
    configure()
    assert not DATASET.exists(), 'Preserve prior registration'
    runner.verify()
    selection = read(OUT/'raw-selection.json')
    prior = set()
    for p in (ROOT/'data/qa').rglob('*.info.json'):
        if OUT not in p.parents:
            source_id = read(p).get('id')
            if source_id:
                prior.add(source_id)
    clips = []
    for spec in selection['clips']:
        assert spec['source_id'] not in prior
        assert spec['hand'] == 'right', 'Frozen elbow V5 currently targets right arm'
        source = ROOT/spec['input']; target = OUT/'clips'/(spec['id']+'.mp4')
        target.parent.mkdir(parents=True, exist_ok=True)
        assert not target.exists()
        subprocess.run(['ffmpeg','-v','error','-nostdin','-n','-i',str(source),'-vf',
            f"trim=start_frame={spec['start_frame']}:end_frame={spec['end_frame_exclusive']},setpts=PTS-STARTPTS",
            '-fps_mode','passthrough','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
            '-movflags','+faststart',str(target)], check=True)
        cap = cv2.VideoCapture(str(target))
        video = dict(width=int(cap.get(3)),height=int(cap.get(4)),fps=cap.get(5))
        times, differences, identical, previous = [], [], 0, None
        x0,y0,x1,y1 = [round(v*d) for v,d in zip(spec['roi'],[video['width'],video['height']]*2)]
        while True:
            ok, im = cap.read()
            if not ok: break
            times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000,5))
            raw = cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
            if previous is not None:
                identical += int(np.array_equal(raw,previous))
                differences.append(float(np.abs(raw.astype(float)-previous).mean()))
            previous = raw
        cap.release()
        assert 59 <= video['fps'] <= 60.01
        assert len(times) == spec['end_frame_exclusive']-spec['start_frame']
        assert np.allclose(times,np.arange(len(times))/video['fps'],atol=.00001)
        assert all(0 <= i < len(times) for i in spec['fixed_review_frames'])
        assert abs(spec['source_start']-spec['start_frame']/video['fps']) < 1e-5
        clips.append(dict(spec,path=target.relative_to(ROOT).as_posix(),sha256=digest(target),
            source_input_sha256=digest(source),source_info_sha256=digest(ROOT/spec['info']),
            video=video,frame_count=len(times),times=times,
            raw_cadence=dict(adjacent_identical_roi_frames=identical,edges=len(differences),
                mean_abs_gray_difference_quantiles=np.quantile(differences,[0,.25,.5,.75,1]).tolist(),
                caveat='Nonidentical decoded frames do not prove native camera rate or original speed.')))
    code = runner.POLICIES + ['scripts/validate_independent_v5.py','scripts/validate_v5_occlusion.py','scripts/human_review.html']
    write(DATASET,dict(id=OUT.name,registered_utc=now(),clips=clips,
        registration='Raw-only selection and fixed review frames before inference; retain all outcomes including no trigger.',
        prior_source_ids=sorted(prior),selection_sha256=digest(OUT/'raw-selection.json'),
        code_sha256={p:digest(ROOT/p) for p in code},freeze_sha256=digest(runner.frozen.FREEZE),
        rules=selection['rules'],limits=selection['limits']))
    packet=OUT/'human-review';packet.mkdir(exist_ok=False);(packet/'images').mkdir()
    template=dict(schema='motion-human-review-v1',packet_id=OUT.name+'-fixed',
        dataset_sha256=digest(DATASET),status='DRAFT',human_attestation=False,
        reviewer_profile_required=True,reviewer=dict(name='',reviewed_at='',kind='general',qualification=''),frames=[])
    meta=[]
    for s in clips:
        meta.append(dict(id=s['id'],title=s['title'],url=s['url'],video='../clips/'+s['id']+'.mp4',
            fps=s['video']['fps'],roi=s['roi'],category=s['category'],conditions=s['conditions'],source_start=s['source_start']))
        cap=cv2.VideoCapture(str(ROOT/s['path']))
        for i,t in enumerate(s['times']):
            ok,im=cap.read();assert ok
            if i not in s['fixed_review_frames']:continue
            name=f"images/{s['id']}-{i:04d}.png";assert cv2.imwrite(str(packet/name),im)
            template['frames'].append(dict(key=s['id']+'/'+str(i),clip_id=s['id'],frame_index=i,t=t,
                image=name,source_sha256=s['sha256'],image_sha256=digest(packet/name),
                width=s['video']['width'],height=s['video']['height'],joints=blank_joints(),phase='uncertain',note=''))
        cap.release()
    write(packet/'labels-template.json',template)
    payload=json.dumps(dict(template=template,clips=meta,title='V5 真实自遮挡挑战 · 待人工复核',
        notice='先选帧后运行模型。只看原图；被遮挡或看不清请标不确定。示范片段不用于原速运动学结论。'),ensure_ascii=False).replace('<','\\u003c')
    (packet/'index.html').write_text((ROOT/'scripts/human_review.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',payload),encoding='utf-8')
    write(OUT/'registration-receipt.json',dict(dataset_sha256=digest(DATASET),registered_before_model_run=True,
        human_review_status='PENDING',blind_packet_sha256={str(p.relative_to(packet)):digest(p) for p in packet.rglob('*') if p.is_file()}))
    verify()
    print('Registered',[(s['id'],s['frame_count']) for s in clips],flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','run','verify']);args=p.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='run':
        verify();runner.run();verify()
    else:verify();print('Frozen files and registration verified')
