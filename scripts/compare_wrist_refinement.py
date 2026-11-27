"""Compare reciprocal wrist identity repair against frozen elbow-v2 output."""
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
from backend.wrist_refinement import refine_wrist_identity,WRIST_RULES
from evaluate_pose_annotations import evaluate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path);p.add_argument('annotations',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--extra-reference',type=Path)
    args=p.parse_args()
    base=json.loads(args.baseline.read_text(encoding='utf-8'))
    annotation=json.loads(args.annotations.read_text(encoding='utf-8'))
    session=store.session_by_id(annotation['source_session']);video=session['video']
    if digest(store.DATA/session['id']/'video.mp4')!=annotation['source_sha256']:
        raise ValueError('Video source hash mismatch')
    frames=refine_wrist_identity(base['frames'],video['width'],video['height'])
    result=deepcopy(base);result.update(frames=frames,inference_mode='elbow-v2-plus-wrist-association',
        job_id='wrist-association-v1',created=store.now(),wrist_refinement_rules=WRIST_RULES,
        notice='Offline 2D association candidate; wrist XY only. Elbow v2 is preserved. NOT promoted to automatic measurement.')
    result['metrics']=measure(frames,video,base['clip'],base['hand'])
    args.output.mkdir(parents=True,exist_ok=True)
    target=args.output/'wrist-associated.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    evaluation={name:evaluate(annotation,r) for name,r in [('elbow-v2',base),('wrist-associated',result)]}
    (args.output/'evaluation.json').write_text(json.dumps(evaluation,ensure_ascii=False,indent=2),encoding='utf-8')
    changed=[i for i,f in enumerate(frames) if f['wrist_refinement']['applied']]
    refs={f['frame_index'] for f in annotation['frames']}
    reference_rows={f['frame_index']:f for f in annotation['frames']}
    if args.extra_reference:
        extra=json.loads(args.extra_reference.read_text(encoding='utf-8'))
        for key in ('source_sha256','width','height','fps','hand'):
            if extra[key]!=annotation[key]:raise ValueError('Incompatible extra reference')
        if refs & {f['frame_index'] for f in extra['frames']}:
            raise ValueError('Extra reference must not overwrite frozen references')
        extra_evaluation={name:evaluate(extra,r) for name,r in [('elbow-v2',base),('wrist-associated',result)]}
        (args.output/'exit-evaluation.json').write_text(json.dumps(extra_evaluation,ensure_ascii=False,indent=2),encoding='utf-8')
        reference_rows.update({f['frame_index']:f for f in extra['frames']})
        refs.update(reference_rows)
    transitions=[i for i in range(1,len(frames)) if frames[i]['wrist_refinement']['applied']!=frames[i-1]['wrist_refinement']['applied']]
    for a,b in zip(base['frames'],frames):
        assert a.get('refinement')==b.get('refinement')
        if a['landmarks']:
            assert all(x==y for j,(x,y) in enumerate(zip(a['landmarks'],b['landmarks'])) if j not in (15,16))
    audit={'changed_frames':changed,'unannotated_changed_frames':sorted(set(changed)-refs),
           'transition_pairs':[[i-1,i] for i in transitions],
           'unannotated_transition_frames':sorted({j for i in transitions for j in (i-1,i)}-refs),
           'non_wrist_landmarks_identical':True,'elbow_refinement_audit_identical':True,
           'quality_summary':result['metrics']['quality_summary'],
           'before_metrics':base['metrics'],'after_metrics':result['metrics']}
    wrist=16 if base['hand']=='right' else 15
    audit['transitions']=[]
    for i in transitions:
        row={'frame_index':i,'t':frames[i]['t'],'entering':frames[i]['wrist_refinement']['applied']}
        expected=None
        if i in reference_rows and i-1 in reference_rows:
            expected=np.array(reference_rows[i]['wrist']['xy'])-reference_rows[i-1]['wrist']['xy']
            row['reference_step_px']=float(np.linalg.norm(expected))
        for name,r in [('before',base),('after',result)]:
            pts=[r['frames'][j]['landmarks'][wrist][:2] for j in (i-1,i)]
            step=(np.array(pts[1])-pts[0])*[video['width'],video['height']]
            row[name+'_step_px']=float(np.linalg.norm(step))
            row[name+'_step_vector_distance_px']=float(np.linalg.norm(step-expected)) if expected is not None else None
        audit['transitions'].append(row)
    (args.output/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    manifest={'source_sha256':annotation['source_sha256'],'baseline_sha256':digest(args.baseline),
              'annotation_sha256':digest(args.annotations),'result_sha256':digest(target),
              'extra_reference_sha256':digest(args.extra_reference) if args.extra_reference else None,
              'code_sha256':digest(Path(__file__).resolve().parents[1]/'backend/wrist_refinement.py'),
              'rules':WRIST_RULES,'automatic_measurement':'NOT_PROMOTED',
              'limitations':'Known clip and non-blind visual estimates. Wrist identity association is not anatomical accuracy.'}
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in audit.items() if k not in ('before_metrics','after_metrics')}))
    for name,r in evaluation.items():print(name,json.dumps(r['summary']['all']))


if __name__=='__main__':main()
