"""Freeze and compare temporal v2 against baseline and unchanged v1 artifacts."""
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,verify_hashes,FREEZE
from scripts.run_elbow_candidate_experiment import specs
from scripts.elbow_candidate_temporal_v2 import RULES,smooth_candidates
from scripts.evaluate_side_elbow_review import validate

V1=ROOT/'data/qa/elbow-candidate-v1'
OUT=ROOT/'data/qa/elbow-candidate-v2'


def trajectory(base,frames,width,height):
    steps=[];reversals=[];strict=[]
    for i in range(1,len(base)):
        if not all(f['landmarks'] for f in (base[i-1],base[i],frames[i-1],frames[i])):continue
        xy=lambda f:np.array(f['landmarks'][14][:2])*[width,height]
        old=xy(base[i])-xy(base[i-1]);new=xy(frames[i])-xy(frames[i-1])
        steps.append(dict(from_frame=i-1,to_frame=i,baseline_step_px=float(np.linalg.norm(old)),
                          candidate_step_px=float(np.linalg.norm(new)),added_step_px=float(np.linalg.norm(new)-np.linalg.norm(old)),
                          correction_step_px=float(np.linalg.norm(new-old))))
    by_index={r['to_frame']:r for r in steps}
    for i in range(1,len(base)-1):
        if i not in by_index or i+1 not in by_index:continue
        xy=lambda f:np.array(f['landmarks'][14][:2])*[width,height]
        a,b=xy(base[i])-xy(base[i-1]),xy(base[i+1])-xy(base[i])
        x,y=xy(frames[i])-xy(frames[i-1]),xy(frames[i+1])-xy(frames[i])
        if np.dot(a,b)>=0 and np.dot(x,y)<-1e-8:
            strict.append(i)
            if min(np.linalg.norm(x),np.linalg.norm(y))>=2:reversals.append(i)
    return dict(steps=steps,new_reversals_2px=reversals,new_reversals_strict=strict,
                max_added_step_px=max([r['added_step_px'] for r in steps] or [0]),
                max_correction_step_px=max([r['correction_step_px'] for r in steps] or [0]))


def main():
    items=specs();verify_hashes(read(FREEZE));OUT.mkdir(exist_ok=False)
    assert digest(ROOT/'scripts/elbow_candidate_policy.py')==read(V1/'manifest.json')['policy_sha256']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in [V1/'manifest.json',V1/'run.json',V1/'verdict.json']+
            [V1/x['spec']['id']/'candidate.json' for x in items]+
            [x['folder']/'candidate.json' for x in items]}
    manifest=dict(status='REGISTERED_BEFORE_RUN',rules=RULES,spatial_admission='V1 applied mask only; never widen',
                  policy_sha256=digest(ROOT/'scripts/elbow_candidate_temporal_v2.py'),
                  runner_sha256=digest(Path(__file__)),input_sha256=hashes,
                  reference_scope='Known two human points, reused five clips. Development comparison, not blind validation.',
                  coordinate_kind='offline temporal fusion estimate; not raw RTMW localization',uses_future_frames=True)
    write(OUT/'manifest.json',manifest)
    report=dict(status='RUNNING',manifest_sha256=digest(OUT/'manifest.json'),clips=[])
    write(OUT/'run.json',report)
    for item in items:
        s=item['spec'];name=s['id'];print(name,flush=True)
        base=read(item['folder']/'candidate.json')['frames'];old=read(V1/name/'candidate.json')['frames']
        w,h=s['video']['width'],s['video']['height']
        frames,audit=smooth_candidates(base,old,w,h)
        target=OUT/name;target.mkdir()
        before,after=trajectory(base,old,w,h),trajectory(base,frames,w,h)
        for i,(a,b,c) in enumerate(zip(base,old,frames)):
            if a['landmarks']!=c['landmarks']:
                assert b['offline_elbow_candidate']['applied']
                assert all(a['landmarks'][j]==c['landmarks'][j] for j in range(33) if j!=14)
                assert a['landmarks'][14][2:]==c['landmarks'][14][2:] and c['landmarks'][14][3]<.6
        assert all(x['correction_step_px']<=.5*x['baseline_step_px']+1e-5 for x in after['steps'])
        assert not after['new_reversals_strict']
        write(target/'candidate.json',dict(frames=frames,video=s['video'],source_sha256=s['sha256'],
              measurement_approved=False,coordinate_kind='temporal_fusion_estimate',policy_sha256=manifest['policy_sha256']))
        write(target/'audit.json',audit);write(target/'trajectory.json',dict(v1=before,v2=after))
        summary=dict(id=name,frame_count=len(base),v1_changed=sum(x['offline_elbow_candidate']['applied'] for x in old),
            v2_changed=len(audit['changed_frames']),changed_frames=audit['changed_frames'],
            v1_max_added_step_px=before['max_added_step_px'],v2_max_added_step_px=after['max_added_step_px'],
            v1_new_reversals=before['new_reversals_2px'],v2_new_reversals=after['new_reversals_2px'],
            v2_strict_reversals=after['new_reversals_strict'],solver=audit.get('projection'),
            global_reversal_scale=audit.get('global_reversal_scale'),spatial_fallback=audit.get('post_fusion_spatial_failures'))
        report['clips'].append(summary);write(OUT/'run.json',report)
        print(summary,flush=True)
    refroot=ROOT/'data/qa/side-elbow-diagnosis-v1'
    refpath=refroot/'human-evaluation-fbd1dc76c4a5/human-review.json'
    refs=read(refpath);validate(refs,read(refroot/'human-review-2/labels-template.json'))
    assert digest(refpath)==read(refroot/'human-evaluation-fbd1dc76c4a5/evaluation.json')['human_review_sha256']
    models={'baseline':read(ROOT/'data/qa/clear-teaching-v1/results/side-arm/candidate.json')['frames'],
            'v1':read(V1/'side-arm/candidate.json')['frames'],'v2':read(OUT/'side-arm/candidate.json')['frames']}
    points=[]
    for ref in refs['frames']:
        i=ref['index'];row=dict(index=i,source_t=ref['source_t'],human_status=ref['status'],human_xy=ref['xy'])
        if ref['status']=='visible':row['distance_px']={name:float(np.linalg.norm(np.array(f[i]['landmarks'][14][:2])*[1080,1920]-ref['xy'])) for name,f in models.items()}
        points.append(row)
    risks=[dict(index=i,applied=models['v2'][i]['offline_elbow_temporal']['applied']) for i in (77,78,82,83,84,86)]
    for p,sha in hashes.items():assert digest(ROOT/p)==sha
    assert digest(ROOT/'scripts/elbow_candidate_temporal_v2.py')==manifest['policy_sha256']
    verify_hashes(read(FREEZE))
    report.update(status='COMPLETED_OFFLINE_ONLY',human_review_sha256=digest(refpath),human_reference_results=points,
                  known_risks=risks,production_promoted=False,production_and_v1_hashes_verified=True)
    write(OUT/'run.json',report);print('Human references',points,flush=True)


if __name__=='__main__':main()
