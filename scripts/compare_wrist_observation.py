"""Compare actual current-image observations with frozen association and estimates."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import store
from backend.metrics import measure
from backend.wrist_observation import refine_observed_wrists,OBSERVATION_RULES
from evaluate_pose_annotations import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('estimate',type=Path)
    p.add_argument('annotations',type=Path);p.add_argument('exit_reference',type=Path)
    p.add_argument('observations',type=Path,nargs=3);p.add_argument('output',type=Path)
    args=p.parse_args();load=lambda x:json.loads(x.read_text(encoding='utf-8'))
    base,estimate,a,extra=map(load,[args.baseline,args.estimate,args.annotations,args.exit_reference])
    obs=[load(path) for path in args.observations]
    for expected,r in zip(('original','padded','flipped'),obs):
        if r.get('variant','original')!=expected:raise ValueError('Observation variant order mismatch')
        if r['source_sha256']!=a['source_sha256'] or r['model_sha256']!=obs[0]['model_sha256'] or r['pose_sha256']!=obs[0]['pose_sha256']:
            raise ValueError('Observation provenance mismatch')
    for k in ('source_sha256','width','height','fps','hand'):
        if a[k]!=extra[k]:raise ValueError('Reference mismatch')
    if [x['t'] for x in base['frames']]!=[x['t'] for x in estimate['frames']]:raise ValueError('Estimate alignment mismatch')
    session=store.session_by_id(a['source_session']);video=session['video']
    digest=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    if digest(store.DATA/session['id']/'video.mp4')!=a['source_sha256']:raise ValueError('Source mismatch')
    frames=refine_observed_wrists(base['frames'],[r['frames'] for r in obs],video['width'],video['height'])
    result=deepcopy(base);result.update(frames=frames,job_id='wrist-image-observation-v3',created=store.now(),
        inference_mode='current-image-observation',wrist_observation_rules=OBSERVATION_RULES,
        notice='Current-image RTMW wrist coordinates, no interpolation. Research candidate; uncalibrated measurements excluded.')
    result['metrics']=measure(frames,video,base['clip'],base['hand'])
    args.output.mkdir(parents=True,exist_ok=True);target=args.output/'wrist-observed.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    variants={'association-v1':base,'temporal-estimate-v2':estimate,'image-observation-v3':result}
    for name,ref in [('evaluation',a),('exit-evaluation',extra)]:
        report={label:evaluate(ref,r) for label,r in variants.items()}
        (args.output/f'{name}.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    refs={r['frame_index']:r for ref in (a,extra) for r in ref['frames']}
    changed=[i for i,f in enumerate(frames) if f['wrist_observation']['applied']]
    wrist=16 if base['hand']=='right' else 15;rtm_index=10 if base['hand']=='right' else 9
    diagnostics=[]
    for i,ref in sorted(refs.items()):
        record={'frame_index':i,'reference_px':ref['wrist']['xy'],'model_distances_px':{}}
        for label,r in zip(('original','padded','flipped'),obs):
            q=r['frames'][i]['keypoints']
            record['model_distances_px'][label]=float(np.linalg.norm(np.array(q[rtm_index])-ref['wrist']['xy'])) if q else None
        diagnostics.append(record)
    (args.output/'raw-model-diagnostics.json').write_text(json.dumps(diagnostics,indent=2),encoding='utf-8')
    boundaries=[]
    for i in sorted({j for k in changed for j in (k,k+1) if j<len(frames)}):
        reference=np.array(refs[i]['wrist']['xy'])-refs[i-1]['wrist']['xy'] if i in refs and i-1 in refs else None
        row={'frames':[i-1,i],'reference_step_px':float(np.linalg.norm(reference)) if reference is not None else None}
        for label,r in variants.items():
            xy=[r['frames'][j]['landmarks'][wrist][:2] for j in (i-1,i)]
            step=(np.array(xy[1])-xy[0])*[video['width'],video['height']]
            row[label]={'step_px':float(np.linalg.norm(step)),
                'reference_vector_distance_px':float(np.linalg.norm(step-reference)) if reference is not None else None}
        boundaries.append(row)
    for before,after in zip(base['frames'],frames):
        assert before.get('refinement')==after.get('refinement')
        assert before.get('wrist_refinement')==after.get('wrist_refinement')
        if before['landmarks']:
            assert all(x==y for j,(x,y) in enumerate(zip(before['landmarks'],after['landmarks'])) if j not in (15,16))
        assert 'wrist_bridge' not in after,'An estimate must not masquerade as a current-image observation'
    audit={'observed_frames':changed,'unannotated_observed_frames':sorted(set(changed)-refs.keys()),
        'boundaries':boundaries,'all_non_wrist_points_identical':True,'prior_refinement_records_identical':True,
        'temporal_estimated_frames':0,'metrics':result['metrics'],
        'decision':'Promising image observation on known clip; NOT promoted to workbench automatic measurement.'}
    (args.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'source_sha256':a['source_sha256'],'baseline_sha256':digest(args.baseline),'estimate_sha256':digest(args.estimate),
        'annotation_sha256':digest(args.annotations),'exit_reference_sha256':digest(args.exit_reference),
        'observation_sha256':[digest(path) for path in args.observations],'model_sha256':obs[0]['model_sha256'],
        'candidate_sha256':digest(target),'rules':OBSERVATION_RULES,
        'code_sha256':{path:digest(Path(path)) for path in ['backend/wrist_observation.py','backend/quality.py','scripts/inspect_rtmw_candidates.py']},
        'limitations':'Same-model transforms are robustness checks, not independent models. Known non-blind labels, uncalibrated scores.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k!='metrics'},indent=2))


if __name__=='__main__':main()
