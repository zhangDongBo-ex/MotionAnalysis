"""Compare fixed elbow-only fusion rules against frozen visual annotations."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import store
from backend.metrics import measure, elbow_angle
from backend.refinement import refine_elbows, RULES, BURST_RULES
from evaluate_pose_annotations import evaluate
from review_refinement_boundaries import review


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def geometry(result, width, height):
    elbow = 14 if result['hand'] == 'right' else 13
    sh, wrist = elbow-2, elbow+2
    lengths, steps, angles = [], [], []
    previous = None
    for f in result['frames']:
        if not f['landmarks']:
            previous = None
            continue
        p = np.array(f['landmarks'])[:, :2]*[width, height]
        lengths.append([float(np.linalg.norm(p[elbow]-p[sh])), float(np.linalg.norm(p[elbow]-p[wrist]))])
        angle = elbow_angle(f, result['hand'], width, height)
        if angle is not None: angles.append(angle)
        if previous is not None: steps.append(float(np.linalg.norm(p[elbow]-previous)))
        previous = p[elbow]
    return {'projected_upper_arm_range_px': [round(min(x[0] for x in lengths),2),round(max(x[0] for x in lengths),2)],
            'projected_forearm_range_px': [round(min(x[1] for x in lengths),2),round(max(x[1] for x in lengths),2)],
            'max_elbow_step_px': round(max(steps),2), 'elbow_angle_range': [min(angles),max(angles)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('forward',type=Path);p.add_argument('backward',type=Path)
    p.add_argument('annotations',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--legacy-result', type=Path, help='Verify v1 exactly reproduces the frozen prior result')
    args=p.parse_args();f=json.loads(args.forward.read_text(encoding='utf-8'));b=json.loads(args.backward.read_text(encoding='utf-8'))
    a=json.loads(args.annotations.read_text(encoding='utf-8'))
    for key in ('clip','roi','hand','model','model_sha256','mediapipe_version'):
        if f[key]!=b[key]: raise ValueError(f'Incompatible inference provenance: {key}')
    s=store.session_by_id(a['source_session']);video=s['video']
    if digest(store.DATA/s['id']/'video.mp4') != a['source_sha256']: raise ValueError('Source hash mismatch')
    args.output.mkdir(parents=True,exist_ok=True)
    variants={'forward':f,'backward':b}
    for name,gated,policy in [('elbow-only',False,'legacy-v1'),('gated-elbow',True,'legacy-v1'),
                              ('burst-elbow-v2',True,'burst-v2')]:
        frames=refine_elbows(f['frames'],b['frames'],video['width'],video['height'],f['hand'],gated,policy=policy)
        r={k:deepcopy(v) for k,v in f.items() if k not in ('frames','metrics','elapsed_seconds','job_id')}
        r.update(job_id=name,created=store.now(),inference_mode=name,frames=frames,
                 refinement_rules=(BURST_RULES if policy=='burst-v2' else RULES) if gated else None,
                 notice='Experimental 2D elbow-only fusion. Shoulder, wrist and all other joints preserved from forward. No calibrated accuracy claim.',
                 metrics=measure(frames,video,f['clip'],f['hand']))
        variants[name]=r
        (args.output/f'{name}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.legacy_result:
        old=json.loads(args.legacy_result.read_text(encoding='utf-8'))
        assert [(x['t'],x['landmarks'],x['refinement']) for x in old['frames']]==[
            (x['t'],x['landmarks'],x['refinement']) for x in variants['gated-elbow']['frames']], 'Legacy replay differs'
    report={name:evaluate(a,r) for name,r in variants.items()}
    wrist=16 if f['hand']=='right' else 15;elbow=wrist-2
    audit={}
    for name,r in variants.items():
        transitions=[]
        correction_step_fractions=[]
        for i in range(1,len(r['frames'])):
            originals=[f['frames'][j]['landmarks'] for j in (i-1,i)]
            candidates=[r['frames'][j]['landmarks'] for j in (i-1,i)]
            if all(originals+candidates):
                raw_step=(np.array(originals[1][elbow][:2])-originals[0][elbow][:2])*[video['width'],video['height']]
                new_step=(np.array(candidates[1][elbow][:2])-candidates[0][elbow][:2])*[video['width'],video['height']]
                base=float(np.linalg.norm(raw_step));change=float(np.linalg.norm(new_step-raw_step))
                correction_step_fractions.append(change/base if base>1e-9 else 0. if change<1e-9 else float('inf'))
            active=r['frames'][i].get('refinement',{}).get('applied',False)
            previous=r['frames'][i-1].get('refinement',{}).get('applied',False)
            if active != previous:
                steps=[]
                for source in (f,r):
                    pts=[source['frames'][j]['landmarks'] for j in (i-1,i)]
                    steps.append(round(float(np.linalg.norm((np.array(pts[1][elbow][:2])-pts[0][elbow][:2])*[video['width'],video['height']])),2) if all(pts) else None)
                transitions.append({'t':r['frames'][i]['t'],'applied':active,'before_step_px':steps[0],'candidate_step_px':steps[1]})
        audit[name]={'geometry':geometry(r,video['width'],video['height']),
            'max_correction_step_fraction':max(correction_step_fractions,default=None),
            'transitions':transitions,
            'quality_summary':r['metrics']['quality_summary'],
            'wrist_identical_frames':sum(bool(x['landmarks'] and y['landmarks'] and x['landmarks'][wrist]==y['landmarks'][wrist]) for x,y in zip(f['frames'],r['frames'])),
            'corrected_frames':[x['t'] for x in r['frames'] if x.get('refinement',{}).get('applied')],
            'wrist_height_series_identical': [x['wrist_height'] for x in f['metrics']['series']]==[x['wrist_height'] for x in r['metrics']['series']]}
        if name in ('elbow-only','gated-elbow','burst-elbow-v2'):
            assert all(all(p==q for j,(p,q) in enumerate(zip(x['landmarks'],y['landmarks'])) if j!=elbow)
                       for x,y in zip(f['frames'],r['frames']) if x['landmarks'] and y['landmarks'])
        print(name,json.dumps(report[name]['summary']['fast_window']),flush=True)
    (args.output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (args.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    # Freeze comparisons to ALL old boundaries, including the runs v2 suppresses.
    # Only available once references cover all original v1 corrected/boundary frames.
    if any('boundary_frames' in ref.get('groups',[]) for ref in a['frames']):
        boundary={name:review(a,f,variants[name],boundary_source=variants['gated-elbow'])
                  for name in ('gated-elbow','burst-elbow-v2')}
        (args.output/'boundary-audit.json').write_text(json.dumps(boundary,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'source_sha256':a['source_sha256'],'annotation_sha256':digest(args.annotations),
              'forward_sha256':digest(args.forward),'backward_sha256':digest(args.backward),'rules':RULES,
              'burst_rules':BURST_RULES,
              'refinement_code_sha256':digest(Path(__file__).resolve().parents[1]/'backend/refinement.py'),
              'legacy_result_sha256':digest(args.legacy_result) if args.legacy_result else None,
              'candidate_result_sha256':digest(args.output/'burst-elbow-v2.json'),
              'automatic_measurement':'NOT_PROMOTED',
              'note':'Reuses exact-video forward/backward inference. Known clip and known visual labels: exploratory, not independent validation.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':main()
