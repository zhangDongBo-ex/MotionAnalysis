"""Audit temporal wrist-exit estimates separately from reliable observations."""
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
from backend.wrist_bridge import bridge_wrist_exits,BRIDGE_RULES
from evaluate_pose_annotations import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('annotations',type=Path)
    p.add_argument('exit_reference',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();load=lambda x:json.loads(x.read_text(encoding='utf-8'))
    base,a,extra=map(load,[args.baseline,args.annotations,args.exit_reference])
    for k in ('source_sha256','width','height','fps','hand'):
        if a[k]!=extra[k]:raise ValueError('Extra reference mismatch')
    digest=lambda x:hashlib.sha256(x.read_bytes()).hexdigest()
    session=store.session_by_id(a['source_session']);video=session['video']
    if digest(store.DATA/session['id']/'video.mp4')!=a['source_sha256']:raise ValueError('Video hash mismatch')
    frames=bridge_wrist_exits(base['frames'],video['width'],video['height'],base['hand'])
    candidate=deepcopy(base);candidate.update(frames=frames,job_id='wrist-exit-estimate-v2',
        created=store.now(),inference_mode='temporal-estimate-NOT-observation',wrist_bridge_rules=BRIDGE_RULES,
        notice='Unresolved wrist identity. Temporal estimates are diagnostic only, excluded from angle and wrist-height statistics.')
    candidate['metrics']=measure(frames,video,base['clip'],base['hand'])
    args.output.mkdir(parents=True,exist_ok=True);target=args.output/'wrist-exit-estimated.json'
    target.write_text(json.dumps(candidate,ensure_ascii=False,indent=2),encoding='utf-8')
    for name,ref in [('evaluation',a),('exit-evaluation',extra)]:
        result={name:evaluate(ref,r) for name,r in [('wrist-v1',base),('exit-estimate',candidate)]}
        (args.output/f'{name}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    wrist=16 if base['hand']=='right' else 15
    changed=[i for i,f in enumerate(frames) if f.get('wrist_bridge',{}).get('estimated')]
    refs={r['frame_index']:r for ref in (a,extra) for r in ref['frames']}
    edges=sorted({j for i in changed for j in (i,i+1) if j<len(frames)})
    transitions=[]
    for i in edges:
        entry={'frames':[i-1,i],'t':frames[i]['t']}
        reference=np.array(refs[i]['wrist']['xy'])-refs[i-1]['wrist']['xy'] if i in refs and i-1 in refs else None
        entry['reference_step_px']=float(np.linalg.norm(reference)) if reference is not None else None
        for name,r in [('before',base),('after',candidate)]:
            xy=[r['frames'][j]['landmarks'][wrist][:2] for j in (i-1,i)]
            delta=(np.array(xy[1])-xy[0])*[video['width'],video['height']]
            entry[name+'_step_px']=float(np.linalg.norm(delta))
            entry[name+'_vector_distance_px']=float(np.linalg.norm(delta-reference)) if reference is not None else None
        transitions.append(entry)
    for original,updated in zip(base['frames'],frames):
        assert original.get('refinement')==updated.get('refinement')
        assert original.get('wrist_refinement')==updated.get('wrist_refinement')
        if original['landmarks']:
            assert all(x==y for j,(x,y) in enumerate(zip(original['landmarks'],updated['landmarks'])) if j!=wrist)
    report={'estimated_frames':changed,'unannotated_estimates':sorted(set(changed)-refs.keys()),
        'transitions':transitions,'non_target_landmarks_identical':True,
        'previous_elbow_and_wrist_audits_identical':True,'quality_summary':candidate['metrics']['quality_summary'],
        'candidate_metrics':candidate['metrics'],
        'decision':'Unresolved identity; diagnostic estimates only. NOT promoted to automatic measurement.'}
    (args.output/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'source_sha256':a['source_sha256'],'baseline_sha256':digest(args.baseline),
        'annotation_sha256':digest(args.annotations),'exit_reference_sha256':digest(args.exit_reference),
        'candidate_sha256':digest(target),'rules':BRIDGE_RULES,
        'code_sha256':{file:digest(Path(file)) for file in ['backend/wrist_bridge.py','backend/quality.py','backend/metrics.py']},
        'note':'Known clip, non-blind visual estimates. Smaller reference distance is not recovered observation accuracy.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='candidate_metrics'},indent=2))


if __name__=='__main__':main()
