"""Register raw-only source selection; evaluate frozen V5 without tuning or labels."""
import argparse
from collections import Counter
from pathlib import Path
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_independent_validation as frozen
from scripts.run_independent_validation import read, write, digest, now

OUT = ROOT / 'data/qa/independent-v5-v1'
DATASET = OUT / 'dataset.json'
POLICIES = ['scripts/elbow_candidate_policy.py', 'scripts/elbow_candidate_temporal_v2.py',
            'scripts/elbow_candidate_temporal_v3.py', 'scripts/elbow_candidate_temporal_v4.py',
            'scripts/elbow_candidate_segmented_v5.py', 'scripts/run_independent_validation.py',
            'scripts/run_elbow_candidate_experiment.py', 'scripts/run_elbow_segmented_v5.py']


def verify():
    frozen.verify_hashes(read(frozen.FREEZE))
    if DATASET.exists():
        data = read(DATASET)
        for name, sha in data['code_sha256'].items():
            assert digest(ROOT / name) == sha, name
        for s in data['clips']:
            assert digest(ROOT / s['path']) == s['sha256']
    return read(DATASET) if DATASET.exists() else None


def prepare():
    import cv2
    import numpy as np
    from scripts.independent_review import blank_joints
    assert not DATASET.exists(), 'Preserve existing registration'
    verify()
    selection = read(OUT / 'raw-selection.json')
    # Prior cached sources are excluded even if never retained for model training.
    seen = set()
    for p in (ROOT / 'data/qa').rglob('*.info.json'):
        if OUT in p.parents:
            continue
        d = read(p)
        if d.get('id'):
            seen.add(d['id'])
    clips = []
    for s in selection['clips']:
        assert s['source_id'] not in seen, 'Not a new source'
        source = ROOT / s['input']
        destination = OUT / 'clips' / (s['id'] + '.mp4')
        destination.parent.mkdir(exist_ok=True)
        assert not destination.exists()
        subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-n', '-i', str(source), '-vf',
            f"trim=start_frame={s['start_frame']}:end_frame={s['end_frame_exclusive']},setpts=PTS-STARTPTS",
            '-fps_mode', 'passthrough', '-an', '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p',
            '-movflags', '+faststart', str(destination)], check=True)
        cap = cv2.VideoCapture(str(destination))
        video = dict(width=int(cap.get(3)), height=int(cap.get(4)), fps=cap.get(5))
        times = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            times.append(round(cap.get(cv2.CAP_PROP_POS_MSEC)/1000, 5))
        cap.release()
        assert len(times) == s['end_frame_exclusive'] - s['start_frame']
        assert 59 <= video['fps'] <= 60.01
        assert np.allclose(times, np.arange(len(times))/video['fps'], atol=.00001)
        assert all(0 <= i < len(times) for i in s['fixed_review_frames'])
        clips.append(dict(s, path=destination.relative_to(ROOT).as_posix(), sha256=digest(destination),
                          source_input_sha256=digest(source), video=video, frame_count=len(times), times=times))
    write(DATASET, dict(id='independent-v5-v1', registered_utc=now(),
        registration='Raw images only; fixed keyframes selected before any inference',
        prior_source_ids=sorted(seen), selection_sha256=digest(OUT/'raw-selection.json'),
        code_sha256={p:digest(ROOT/p) for p in POLICIES + [str(Path(__file__).relative_to(ROOT))]},
        freeze_sha256=digest(frozen.FREEZE),
        scope='New source video; creator or athlete may overlap earlier videos; pretraining exposure unknown',
        rules=['Do not change frozen thresholds or policy after seeing outputs',
               'Report all frames and matched V4/V5 review edges; keep unmasked metrics',
               'Shoulders/wrists must remain unchanged by elbow V5',
               'Human accuracy and false-hide rate remain pending until actual human annotations',
               'No automatic promotion; a failed recovery or gate is retained as a failure'], clips=clips))
    # Generate the blind packet BEFORE inference. Never place model overlays here.
    packet = OUT/'human-review'; packet.mkdir(exist_ok=False); (packet/'images').mkdir()
    template = dict(schema='motion-human-review-v1', packet_id='independent-v5-v1-fixed',
        dataset_sha256=digest(DATASET), status='DRAFT', human_attestation=False,
        reviewer_profile_required=True, reviewer={'name':'','reviewed_at':'','kind':'general','qualification':''}, frames=[])
    meta = []
    for s in clips:
        meta.append(dict(id=s['id'], title=s['title'], url=s['url'], video='../clips/'+s['id']+'.mp4',
            fps=s['video']['fps'], roi=s['roi'], category=s['category'], conditions=s['conditions'], source_start=s['source_start']))
        cap = cv2.VideoCapture(str(ROOT/s['path']))
        for i,t in enumerate(s['times']):
            ok, image = cap.read(); assert ok
            if i not in s['fixed_review_frames']:
                continue
            name = 'images/'+s['id']+f'-{i:04d}.png'
            assert cv2.imwrite(str(packet/name),image)
            template['frames'].append(dict(key=s['id']+'/'+str(i), clip_id=s['id'], frame_index=i,
                t=t, image=name, source_sha256=s['sha256'], image_sha256=digest(packet/name),
                width=s['video']['width'], height=s['video']['height'], joints=blank_joints(), phase='uncertain', note=''))
        cap.release()
    write(packet/'labels-template.json', template)
    payload = json.dumps(dict(template=template, clips=meta, title='V5 新来源验证 · 待人工复核',
        notice='固定帧在运行模型前选定。只显示原画，不提供模型答案；看不清请标不确定。'),ensure_ascii=False).replace('<','\\u003c')
    page=(ROOT/'scripts/human_review.html').read_text(encoding='utf-8').replace('__PACKET_DATA__',payload)
    (packet/'index.html').write_text(page,encoding='utf-8')
    write(OUT/'registration-receipt.json', dict(dataset_sha256=digest(DATASET),
        blind_packet_sha256={str(p.relative_to(packet)):digest(p) for p in packet.rglob('*') if p.is_file()},
        human_review_status='PENDING', registered_before_model_run=True))
    print('Registered',[(s['id'],s['frame_count']) for s in clips],flush=True)


def run():
    from scripts.elbow_candidate_policy import select_candidates
    from scripts.elbow_candidate_temporal_v4 import fuse_candidates as v4_fuse
    from scripts.elbow_candidate_segmented_v5 import fuse_candidates as v5_fuse
    from scripts.run_elbow_candidate_experiment import quality
    from scripts.run_elbow_segmented_v5 import paired_trajectory
    data=verify(); assert data
    assert not (OUT/'run.json').exists(), 'Never silently rerun a registered validation'
    report=dict(status='RUNNING',dataset_sha256=digest(DATASET),started_utc=now(),clips=[])
    write(OUT/'run.json',report)
    # Reuse the frozen forward/reverse/RTMW pipeline with only its output folder redirected.
    frozen.OUT=OUT
    for s in data['clips']:
        base_summary=frozen.run_clip(s)
        folder=OUT/'results'/s['id']; base=read(folder/'candidate.json')['frames']
        variants=[read(folder/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']]
        q=quality(s); w,h=s['video']['width'],s['video']['height']
        v1,a1=select_candidates(base,variants,w,h,q)
        v4,a4=v4_fuse(base,v1,variants,q,w,h)
        v5,a5=v5_fuse(base,v1,variants,q,v4,w,h)
        target=OUT/'comparison'/s['id'];target.mkdir(parents=True,exist_ok=False)
        for name,frames,audit in [('v1',v1,a1),('v4',v4,a4),('v5',v5,a5)]:
            write(target/(name+'.json'),dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
            write(target/(name+'-audit.json'),audit)
        write(target/'pixel-quality.json',q)
        tr={name:paired_trajectory(base,f,w,h,a5['segments']) for name,f in [('v4',v4),('v5',v5)]}
        write(target/'trajectory.json',tr)
        changed={name:[i for i,(a,b) in enumerate(zip(base,frames)) if a['landmarks']!=b['landmarks']] for name,frames in [('v4',v4),('v5',v5)]}
        assert all(a['landmarks']==b['landmarks'] for i,(a,b) in enumerate(zip(v4,v5)) if i in a5['invalid_frames'])
        invariant=all(not a['landmarks'] or all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=14) and a['landmarks'][14][2:]==b['landmarks'][14][2:] for a,b in zip(base,v5))
        assert invariant
        counts=Counter(reason for f in v5 for reason in f['offline_elbow_segment_v5']['reasons'])
        supports=[i for i,f in enumerate(v1) if f['offline_elbow_candidate']['eligible']]
        summary=dict(id=s['id'],frame_count=len(base),baseline=base_summary,changed_from_baseline=changed,
            changed_v5_vs_v4=[i for i,(a,b) in enumerate(zip(v4,v5)) if a['landmarks']!=b['landmarks']],
            review_valid_frames=len(base)-len(a5['invalid_frames']),segments=a5['segments'],invalid_frames=a5['invalid_frames'],
            invalid_reasons=dict(counts),v1_eligible_frames=supports,
            v1_rejection_counts=dict(Counter(r for f in v1 for r in f['offline_elbow_candidate']['failures'])),
            matched_max_added_step_px={k:v['max_added_step_px'] for k,v in tr.items()},
            unmasked_max_added_step_px={k:v['raw_all_edges']['max_added_step_px'] for k,v in tr.items()},
            matched_new_reversals={k:v['new_reversals'] for k,v in tr.items()},
            shoulder_wrist_and_scores_unchanged=invariant,human_accuracy=None,false_hide_rate=None,
            recovery_transitions=[{'before':a-1,'after':a} for a,b in a5['segments'] if a>0],
            admission_changed_frames=[i for i,f in enumerate(v1) if f['offline_elbow_candidate']['applied']])
        report['clips'].append(summary);write(OUT/'run.json',report)
        print(json.dumps({k:v for k,v in summary.items() if k not in ('baseline','invalid_frames')},ensure_ascii=False),flush=True)
    verify()
    report.update(status='COMPLETED_PENDING_HUMAN_REVIEW',finished_utc=now(),production_promoted=False)
    write(OUT/'run.json',report)
    write(OUT/'output-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json') if 'source' not in p.relative_to(OUT).parts}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run']);args=p.parse_args()
    prepare() if args.action=='prepare' else run()
