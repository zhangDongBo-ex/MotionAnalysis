"""Create independent local teaching clips, preserving source presentation times.

prepare: cuts raw clips and fixes 15 raw reference frames, without any inference.
run: freezes completed AI visual references, then evaluates Full and Heavy.
Original course files and existing human reviews are never modified.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import JOINTS, SCHEMA, TEACHING_DATASETS
from scripts.prepare_arm_validation import now, write

SPECS = {
    'teaching-elbow-v1': {'candidate': 'V04', 'crop': [310, 210, 860, 620],
        'description': '本地引拍肘教学 12:45–12:49；短袖近景与慢速分解动作。15 帧按全片时间序列等间隔选定，先完成 AI 原图参考再运行模型。肩中心仍有衣物遮挡，评估仅限二维图像角度。'},
    'teaching-arm-v1': {'candidate': 'V05', 'crop': [420, 270, 990, 660],
        'description': '本地引拍手臂教学 01:15–01:19；单人伸臂与收臂动作。15 帧按全片时间序列等间隔选定，先完成 AI 原图参考再运行模型。快速摆臂模糊及透视缩短需标为不确定，不用于速度测量。'},
}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_timestamps(source, start, end):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-read_intervals', f'{max(0, start-3)}%{end+2}', '-show_frames',
        '-show_entries', 'frame=best_effort_timestamp_time', '-of', 'json', str(source)],
        capture_output=True, check=True, timeout=90)
    values = [float(f['best_effort_timestamp_time']) for f in json.loads(result.stdout)['frames']]
    return [t for t in values if start-1e-6 <= t < end-1e-6]


def verify_timestamps(source_times, clip_times):
    if not source_times or len(source_times) != len(clip_times):
        raise ValueError('Source and cut frame counts differ')
    if any(b <= a for a, b in zip(source_times, source_times[1:])):
        raise ValueError('Source presentation timestamps are not increasing')
    if any(abs(t - (s-source_times[0])) > .0001 for s, t in zip(source_times, clip_times)):
        raise ValueError('Cut does not preserve native presentation times')


def prepare(dataset):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    spec = SPECS[dataset]
    candidates = json.loads((ROOT/'data/qa/local-teaching-video-quality/assessment.json').read_text(encoding='utf-8'))['candidates']
    chosen = next(c for c in candidates if c['id'] == spec['candidate'])
    source = Path(chosen['source_path'])
    out = ROOT/TEACHING_DATASETS[dataset]['directory']
    if out.exists():
        raise ValueError('Output already exists; refusing to overwrite an experiment')
    start, end = chosen['start_s'], chosen['end_s']
    pts = source_timestamps(source, start, end)
    out.mkdir(parents=True)
    command = ['ffmpeg', '-v', 'error', '-nostdin', '-n', '-ss', str(start), '-i', str(source),
        '-vf', f'trim=start=0:end={end-start},setpts=PTS-STARTPTS', '-an', '-fps_mode', 'passthrough',
        '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out/'video.mp4')]
    # The trim filter defines the source window; -t limits unnecessary decoding of long courses.
    command[command.index('-an'):command.index('-an')] = ['-t', str(end-start)]
    subprocess.run(command, check=True, timeout=90)
    cap = cv2.VideoCapture(str(out/'video.mp4'))
    width, height, fps = int(cap.get(3)), int(cap.get(4)), cap.get(5)
    indices = [round(i*(len(pts)-1)/14) for i in range(15)]
    times, selected = [], []
    while True:
        ok, image = cap.read()
        if not ok: break
        i = len(times)
        t = round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, 6)
        times.append(t)
        if i in indices:
            cv2.imwrite(str(out/f'frame-{i:03d}.png'), image)
            selected.append({'index': i, 't': t, 'source_t': pts[i], 'confirmed': False,
                'note': '', 'joints': {j: {'status':'unreviewed','xy':None,'uncertainty_px':None} for j in JOINTS}})
    cap.release()
    verify_timestamps(pts, times)
    if len(selected) != 15:
        raise ValueError('Expected 15 unique raw reference frames')
    seed = {'schema': SCHEMA, 'dataset_id': dataset, 'kind':'ai', 'human_attestation':False,
        'created_at':now(), 'prior_model_exposure':False, 'source_sha256':sha(out/'video.mp4'), 'hand':'right',
        'source':{'url':None, 'kind':'local', 'path':str(source), 'title':source.stem,
            'download_sha256':sha(source), 'start_s':start, 'end_s_exclusive':end},
        'video':{'width':width,'height':height,'fps':fps,'frame_count':len(times),
            'duration':end-start,'timestamps':times},
        'selection':{'method':'15 uniform indices including first/last, fixed before Full/Heavy inference',
            'description':spec['description'],'sample_indices':indices,
            'evaluation_scope':'预先选定的本地新视频样本；同一示范者的两个片段，不代表跨人群泛化。'},
        'crop':spec['crop'],'frames':selected}
    write(out/'ai-reference.json',seed)
    write(out/'source-timing.json',{'schema':'motion-source-pts-v1','source_path':str(source),
        'source_sha256':seed['source']['download_sha256'], 'requested_window':[start,end],
        'source_presentation_times':pts,'clip_presentation_times':times,
        'verified_max_error_s':max(abs(t-(s-pts[0])) for s,t in zip(pts,times)), 'command':command})
    # Grids are a visual coordinate aid only; displayed coordinates remain original pixels.
    font=ImageFont.truetype(r'C:\Windows\Fonts\msyh.ttc',14)
    x0,y0,x1,y1=spec['crop'];cw,ch=x1-x0,y1-y0
    for page in range(3):
        sheet=Image.new('RGB',(cw*3,(ch+30)*2),'#15242e');d=ImageDraw.Draw(sheet)
        for k,row in enumerate(selected[page*5:page*5+5]):
            im=Image.open(out/f'frame-{row["index"]:03d}.png').crop(spec['crop'])
            grid=ImageDraw.Draw(im)
            for x in range((x0//50+1)*50,x1,50):
                grid.line((x-x0,0,x-x0,ch),fill=(120,120,120),width=1)
                grid.text((x-x0+2,2),str(x),fill='#ffec90',font=font)
            for y in range((y0//50+1)*50,y1,50):
                grid.line((0,y-y0,cw,y-y0),fill=(120,120,120),width=1)
                grid.text((2,y-y0+2),str(y),fill='#ffec90',font=font)
            px,py=k%3*cw,k//3*(ch+30)
            sheet.paste(im,(px,py+30))
            d.text((px+5,py+4),f'#{row["index"]} source {row["source_t"]:.3f}s',fill='white',font=font)
        sheet.save(out/f'raw-grid-{page+1}.jpg',quality=96)
    print(f'{dataset}: {len(times)} native frames, 15 samples, source {pts[0]:.6f}..{pts[-1]:.6f}, {fps:.6f} fps',flush=True)


def run(dataset):
    from scripts.prepare_arm_validation import run as run_full
    from backend.pose import infer_video
    from backend.metrics import measure
    from backend.arm_validation import load_assets, validate_frames
    out = ROOT/TEACHING_DATASETS[dataset]['directory']
    comparison = ROOT/TEACHING_DATASETS[dataset]['comparison']
    if (out/'evaluation-plan.json').exists() or comparison.exists():
        raise ValueError('A planned run already exists; refusing to overwrite it')
    seed=json.loads((out/'ai-reference.json').read_text(encoding='utf-8'))
    validate_frames(seed['frames'],seed)
    if seed['kind']!='ai' or seed['human_attestation'] or seed['prior_model_exposure'] or any(f['confirmed'] for f in seed['frames']):
        raise ValueError('Only unconfirmed, model-independent AI references may be frozen')
    if any(p['status']=='unreviewed' for f in seed['frames'] for p in f['joints'].values()):
        raise ValueError('Complete visual references first')
    video=seed['video'];clip={'start':0,'end':video['timestamps'][-1],'anchor':1.1}
    models={name:ROOT/f'models/pose_landmarker_{name}.task' for name in ('full','heavy')}
    plan={'frozen_at':now(),'dataset_id':dataset,'source_sha256':sha(out/'video.mp4'),
        'ai_reference_sha256':sha(out/'ai-reference.json'),
        'model_sha256':{k:sha(p) for k,p in models.items()},'models':['full','heavy'],
        'parameters':{'mode':'VIDEO','hand':'right','roi':[0,0,1,1],'clip':clip,'visibility_threshold':.6},
        'code_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in [
            Path(__file__).resolve(), ROOT/'scripts/prepare_arm_validation.py', ROOT/'backend/pose.py',
            ROOT/'backend/metrics.py', ROOT/'backend/quality.py']},
        'evaluation_scope':'两个模型与参数在本轮推理前固定；同一示范者的两个新片段，AI 参考待人工复核。'}
    write(out/'evaluation-plan.json',plan)
    run_full(out)
    _,_,_,baseline,baseline_hash=load_assets(dataset)
    comparison.mkdir(parents=True)
    if sha(models['heavy'])!=plan['model_sha256']['heavy']:
        raise ValueError('Heavy model changed after freeze')
    frames,sample_hz=infer_video(out/'video.mp4',video,clip,[0,0,1,1],models['heavy'])
    metrics=measure(frames,video,clip,'right')
    if len(frames)!=len(baseline['frames']) or any(a['t']!=b['t'] for a,b in zip(frames,baseline['frames'])):
        raise ValueError('Heavy and Full must use identical frame timestamps')
    raw={'model':'MediaPipe Pose Landmarker Heavy / float16 / v1','model_sha256':plan['model_sha256']['heavy'],
         'mode':'VIDEO','source_sha256':plan['source_sha256'],'frames':frames,'metrics':metrics}
    write(comparison/'diagnostic-input.json',raw)
    rows=[]
    for frame,measurement in zip(frames,metrics['series']):
        joints={}
        for key,i in zip(JOINTS,(12,14,16)):
            p=frame['landmarks'][i] if frame['landmarks'] else None
            joints[key]={'xy':[p[0]*video['width'],p[1]*video['height']] if p else None,
                'confidence':p[3] if p else None,
                'usable':p is not None and p[3]>=.6 and 0<=p[0]<1 and 0<=p[1]<1}
        rows.append({**frame,'joints':joints,'angle':measurement['elbow'] if all(p['usable'] for p in joints.values()) else None})
    if sha(out/'ai-reference.json')!=plan['ai_reference_sha256'] or sha(out/'video.mp4')!=plan['source_sha256']:
        raise ValueError('References or video changed during evaluation')
    write(comparison/'result.json',{'schema':'motion-arm-heavy-comparison-v1','dataset_id':dataset,
        'source_sha256':plan['source_sha256'],'baseline_run_sha256':baseline_hash,
        'ai_reference_sha256':plan['ai_reference_sha256'],'evaluation_plan_sha256':sha(out/'evaluation-plan.json'),
        'model':raw['model'],'model_sha256':raw['model_sha256'],'evaluation_scope':plan['evaluation_scope'],
        'completed_at':now(),'sample_hz':sample_hz,'frames':rows,'metrics':metrics,
        'measurement_approved':False,'production_promoted':False})
    write(comparison/'receipt.json',{'assets':{p.name:sha(p) for p in sorted(comparison.iterdir()) if p.is_file()}})
    print(f'{dataset}: Full + Heavy completed, {len(rows)} matching native frames; human confirmed 0',flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run'])
    parser.add_argument('dataset',choices=list(SPECS))
    args=parser.parse_args()
    (prepare if args.action=='prepare' else run)(args.dataset)
