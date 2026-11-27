"""Audit all corrected and adjacent frames against a frozen annotation revision."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
try:
    from .evaluate_pose_annotations import evaluate
except ImportError:
    from evaluate_pose_annotations import evaluate


def review(annotation, forward, candidate, *, boundary_source=None):
    refs={r['frame_index']:r for r in annotation['frames']}
    a=evaluate(annotation,forward);b=evaluate(annotation,candidate)
    corrections=[i for i,f in enumerate(candidate['frames']) if f.get('refinement',{}).get('applied')]
    transitions=[i for i in range(1,len(candidate['frames'])) if
                 bool(candidate['frames'][i].get('refinement',{}).get('applied')) !=
                 bool(candidate['frames'][i-1].get('refinement',{}).get('applied'))]
    current_transitions=set(transitions)
    if boundary_source is not None:
        if [f['t'] for f in boundary_source['frames']] != [f['t'] for f in candidate['frames']]:
            raise ValueError('Boundary source alignment differs')
        transitions=sorted(set(transitions)|{i for i in range(1,len(boundary_source['frames'])) if
            bool(boundary_source['frames'][i].get('refinement',{}).get('applied')) !=
            bool(boundary_source['frames'][i-1].get('refinement',{}).get('applied'))})
    if set(corrections)-refs.keys(): raise ValueError('Some corrected frames remain unannotated')
    if any(i not in refs or i-1 not in refs for i in transitions):
        raise ValueError('Boundary pair missing reference')
    # Full-clip frame indices equal zero-based decoded source indices in this audit.
    for i in set(corrections)|{j for k in transitions for j in (k-1,k)}:
        if abs(candidate['frames'][i]['t']-refs[i]['t'])>.00001:
            raise ValueError('Frame index / source timestamp mismatch')
    rows=[]
    for p,q in zip(a['points'],b['points']):
        if p['joint']!='elbow':continue
        rows.append({'frame_index':p['frame_index'],'t':p['t'],'split':p['split'],
                     'corrected':p['frame_index'] in corrections,'before_px':p['distance_px'],
                     'after_px':q['distance_px'],'delta_px':round(q['distance_px']-p['distance_px'],3)
                     if p['distance_px'] is not None and q['distance_px'] is not None else None,
                     'before_outside_radius_px':p['outside_radius_px'],'after_outside_radius_px':q['outside_radius_px']})
    edge=[];index=annotation['joint_indices']['elbow'];scale=[annotation['width'],annotation['height']]
    for i in transitions:
        expected=np.array(refs[i]['elbow']['xy'])-refs[i-1]['elbow']['xy']
        record={'frame_index':i,'t':refs[i]['t'],'entering':i in corrections if i in current_transitions else None,
                'candidate_transition':i in current_transitions,
                'reference_step_px':round(float(np.linalg.norm(expected)),2)}
        for name,result in [('before',forward),('after',candidate)]:
            p,q=[result['frames'][j]['landmarks'][index] for j in (i-1,i)]
            step=(np.array(q[:2])-p[:2])*scale
            record[name+'_step_px']=round(float(np.linalg.norm(step)),2)
            record[name+'_step_vector_distance_px']=round(float(np.linalg.norm(step-expected)),2)
        edge.append(record)
    return {'corrected_frames':len(corrections),'annotated_corrected_frames':len(set(corrections)&refs.keys()),
            'boundary_pairs':len(transitions),'rows':rows,'boundaries':edge,
            'summary':{'forward':a['summary'],'candidate':b['summary']}}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotation',type=Path);p.add_argument('forward',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();load=lambda x:json.loads(x.read_text(encoding='utf-8'))
    a,f,c=map(load,[args.annotation,args.forward,args.candidate]);report=review(a,f,c)
    report['provenance']={name:hashlib.sha256(path.read_bytes()).hexdigest() for name,path in
                         [('annotation_sha256',args.annotation),('forward_sha256',args.forward),('candidate_sha256',args.candidate)]}
    report['reference_status']=a['review_status']
    summaries=report['summary']
    new_before=summaries['forward'].get('new_corrections',{}).get('elbow',{}).get('mean_distance_px')
    new_after=summaries['candidate'].get('new_corrections',{}).get('elbow',{}).get('mean_distance_px')
    regression=new_before is not None and new_after is not None and new_after>new_before
    report['decision']={'automatic_measurement':'NO_GO' if regression else 'NEEDS_INDEPENDENT_REVIEW',
                        'new_correction_mean_regression':regression,
                        'reason':'Newly annotated corrections regress on average.' if regression else 'Passing this diagnostic does not establish readiness.',
                        'reference_limit':'Visual estimates, not expert-verified; all conclusions require image review.'}
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'coverage':{k:report[k] for k in ['corrected_frames','annotated_corrected_frames','boundary_pairs']},'boundaries':report['boundaries']},indent=2))


if __name__=='__main__':main()
