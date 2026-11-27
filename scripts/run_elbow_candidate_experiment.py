"""Run registered offline elbow policy on existing observations, then evaluate labels."""
from collections import Counter
from pathlib import Path
import sys
import time
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,verify_hashes,FREEZE
from scripts.elbow_candidate_policy import RULES, select_candidates
from scripts.diagnose_side_elbow import verify_inputs
from scripts.evaluate_side_elbow_review import validate

OUT=ROOT/'data/qa/elbow-candidate-v1'


def specs():
    teaching=verify_inputs()
    old=read(ROOT/'validation/independent-v1-dataset.json')
    runs=read(ROOT/'data/qa/independent-v1/run.json')
    assert runs['dataset_sha256']==digest(ROOT/'validation/independent-v1-dataset.json')
    result=[]
    for collection,data,folder,run in [('teaching',teaching,ROOT/'data/qa/clear-teaching-v1',read(ROOT/'data/qa/clear-teaching-v1/run.json')),
                                     ('independent',old,ROOT/'data/qa/independent-v1',runs)]:
        for s,summary in zip(data['clips'],run['clips']):
            assert s['id']==summary['id'] and digest(ROOT/s['path'])==s['sha256']
            for name,sha in summary['artifact_sha256'].items():assert digest(folder/'results'/s['id']/name)==sha
            result.append(dict(spec=s,collection=collection,folder=folder/'results'/s['id']))
    return result


def quality(spec):
    cap=cv2.VideoCapture(str(ROOT/spec['path']));values=[]
    for t in spec['times']:
        ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-t)<.0001
        # Pixel-only diagnostics use the same source frame and existing person ROI.
        h,w=im.shape[:2];x0,y0,x1,y1=[int(v*z) for v,z in zip(spec['roi'],[w,h,w,h])]
        gray=cv2.cvtColor(im[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY)
        values.append(dict(mean_luminance=float(gray.mean()),saturated_fraction=float(np.mean(gray>=245))))
    assert not cap.read()[0];cap.release()
    for i,q in enumerate(values):q['max_adjacent_luminance_step']=max([abs(q['mean_luminance']-values[j]['mean_luminance']) for j in (i-1,i+1) if 0<=j<len(values)] or [0.])
    return values


def main():
    verify_hashes(read(FREEZE));items=specs();OUT.mkdir(exist_ok=False)
    policy=ROOT/'scripts/elbow_candidate_policy.py'
    manifest=dict(status='REGISTERED_BEFORE_POLICY_RUN',rules=RULES,
                  policy_sha256=digest(policy),runner_sha256=digest(Path(__file__)),freeze_sha256=digest(FREEZE),
                  scope='Development/reused samples; two annotations were already seen. Not a blind holdout.',
                  human_labels_not_used_by_policy=True,
                  clips=[dict(id=x['spec']['id'],collection=x['collection'],source_sha256=x['spec']['sha256'],
                              base_candidate_sha256=digest(x['folder']/'candidate.json')) for x in items])
    write(OUT/'manifest.json',manifest)
    report=dict(status='RUNNING',manifest_sha256=digest(OUT/'manifest.json'),clips=[])
    write(OUT/'run.json',report)
    for item in items:
        spec=item['spec'];folder=item['folder'];started=time.monotonic()
        print(spec['id'],'screening',flush=True)
        baseline=read(folder/'candidate.json')
        variants=[read(folder/f'rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')]
        q=quality(spec)
        frames,runs=select_candidates(baseline['frames'],variants,spec['video']['width'],spec['video']['height'],q)
        target=OUT/spec['id'];target.mkdir()
        write(target/'pixel-quality.json',q)
        write(target/'candidate.json',dict(frames=frames,video=spec['video'],source_sha256=spec['sha256'],
              mode='offline_display_candidate_only',measurement_approved=False,
              base_candidate_sha256=digest(folder/'candidate.json'),policy_sha256=digest(policy)))
        write(target/'runs.json',runs)
        changed=[];steps=[];w,h=spec['video']['width'],spec['video']['height']
        for i,(a,b) in enumerate(zip(baseline['frames'],frames)):
            if a['landmarks']!=b['landmarks']:
                changed.append(i)
                assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=14)
                assert a['landmarks'][14][2:]==b['landmarks'][14][2:] and b['landmarks'][14][3]<.6
                assert not b['offline_elbow_candidate']['measurement_approved']
            if i and all(x['landmarks'] for x in (a,b,baseline['frames'][i-1],frames[i-1])):
                prev_a,prev_b=baseline['frames'][i-1],frames[i-1]
                step=lambda x,y:float(np.linalg.norm((np.array(x['landmarks'][14][:2])-y['landmarks'][14][:2])*[w,h]))
                old,new=step(a,prev_a),step(b,prev_b)
                steps.append(dict(from_frame=i-1,to_frame=i,baseline_step_px=old,candidate_step_px=new,added_step_px=new-old))
        summary=dict(id=spec['id'],collection=item['collection'],frame_count=len(frames),changed_frames=changed,
            spatially_eligible_frames=[i for i,f in enumerate(frames) if f['offline_elbow_candidate']['eligible']],
            rejection_counts=dict(Counter(reason for f in frames for reason in f['offline_elbow_candidate']['failures'])),
            proposed_runs=len(runs),accepted_runs=sum(r['accepted'] for r in runs),
            rejected_run_reasons=dict(Counter(reason for r in runs for reason in r['failures'])),
            max_added_step_px=max([s['added_step_px'] for s in steps] or [0]),
            max_baseline_step_px=max([s['baseline_step_px'] for s in steps] or [0]),
            max_candidate_step_px=max([s['candidate_step_px'] for s in steps] or [0]),
            other_joints_and_scores_unchanged=True,elapsed_seconds=round(time.monotonic()-started,2))
        write(target/'steps.json',steps);write(target/'summary.json',summary)
        report['clips'].append(summary);write(OUT/'run.json',report)
        print(spec['id'],len(changed),'changed;',summary['rejected_run_reasons'],flush=True)
    # Human coordinates are read only after all policy outputs have been saved.
    human_root=ROOT/'data/qa/side-elbow-diagnosis-v1'
    human_path=human_root/'human-evaluation-fbd1dc76c4a5/human-review.json'
    human=read(human_path);validate(human,read(human_root/'human-review-2/labels-template.json'))
    assert digest(human_path)==read(human_root/'human-evaluation-fbd1dc76c4a5/evaluation.json')['human_review_sha256']
    src=next(x for x in items if x['spec']['id']=='side-arm')['folder']
    original=read(src/'candidate.json')['frames'];candidate=read(OUT/'side-arm/candidate.json')['frames']
    rtmw=read(src/'rtmw-original.json')['frames'];refs=[]
    for ref in human['frames']:
        i=ref['index'];record=dict(index=i,source_t=ref['source_t'],human_xy=ref['xy'],human_status=ref['status'])
        if ref['status']=='visible':
            points={'baseline':np.array(original[i]['landmarks'][14][:2])*[1080,1920],
                    'selected_candidate':np.array(candidate[i]['landmarks'][14][:2])*[1080,1920],
                    'unconditional_rtmw':np.array(rtmw[i]['keypoints'][8])}
            record['distance_px']={name:float(np.linalg.norm(xy-ref['xy'])) for name,xy in points.items()}
        record['audit']=candidate[i]['offline_elbow_candidate'];refs.append(record)
    # Previously inspected risks, used for outcome reporting only, never gating.
    risks=[]
    for i in (77,78,82,83,84,86):
        audit=candidate[i]['offline_elbow_candidate']
        risks.append(dict(index=i,applied=audit['applied'],failures=audit['failures'],
                          run_failures=audit.get('run_failures',[])))
    verify_hashes(read(FREEZE));assert digest(policy)==manifest['policy_sha256']
    report.update(status='COMPLETED_OFFLINE_ONLY',human_review_sha256=digest(human_path),human_reference_results=refs,
                  known_side_view_risks=risks,frozen_hashes_verified=True,production_promoted=False,
                  note='All rules are exploratory; the two known labels and reused videos cannot establish generalization.')
    write(OUT/'run.json',report)
    print('Human comparisons',[(r['index'],r.get('distance_px')) for r in refs],flush=True)


if __name__=='__main__':main()
