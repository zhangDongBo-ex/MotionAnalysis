"""Register a single V3 experiment, diagnose V2 constraints, then compare known labels."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import read, write, digest, verify_hashes, FREEZE
from scripts.run_elbow_candidate_experiment import specs
from scripts.run_elbow_temporal_v2 import trajectory
from scripts.elbow_candidate_temporal_v3 import RULES, fuse_candidates
from scripts.elbow_boundary_review import verify_packet
from scripts.evaluate_side_elbow_review import validate

OUT = ROOT / 'data/qa/elbow-candidate-v3'
V1 = ROOT / 'data/qa/elbow-candidate-v1'
V2 = ROOT / 'data/qa/elbow-candidate-v2'
REFS = {
    'boundary13': (ROOT/'data/qa/elbow-boundary-review-v1/evaluation-d687f13ed813/human-review.json', ROOT/'data/qa/elbow-boundary-review-v1/labels-template.json'),
    'previous2': (ROOT/'data/qa/side-elbow-diagnosis-v1/human-evaluation-fbd1dc76c4a5/human-review.json', ROOT/'data/qa/side-elbow-diagnosis-v1/human-review-2/labels-template.json')}


def main():
    items = specs(); verify_packet(); verify_hashes(read(FREEZE))
    paths = [ROOT/'scripts/elbow_candidate_temporal_v3.py', ROOT/'scripts/elbow_candidate_temporal_v2.py',
             ROOT/'scripts/elbow_candidate_policy.py', Path(__file__), FREEZE,
             V1/'manifest.json', V2/'manifest.json', V2/'run.json']
    paths += [p for pair in REFS.values() for p in pair]
    for item in items:
        name = item['spec']['id']
        paths += [item['folder']/'candidate.json', V1/name/'candidate.json', V2/name/'candidate.json']
        paths += [item['folder']/f'rtmw-{v}.json' for v in ['original', 'padded', 'flipped']]
    hashes = {str(p.relative_to(ROOT)): digest(p) for p in paths}
    OUT.mkdir(exist_ok=False)
    write(OUT/'manifest.json', dict(status='REGISTERED_BEFORE_SINGLE_CANDIDATE_RUN', rules=RULES,
        input_sha256=hashes, labels_known_from_previous_development=True,
        label_coordinates_not_policy_inputs=True, scope='Development comparison, not holdout',
        admission_mask_change='Only single-frame gaps with original V1 neighbours and shoulder/elbow agreement',
        preserve_frozen_production=True))
    report = dict(status='RUNNING', manifest_sha256=digest(OUT/'manifest.json'), clips=[])
    write(OUT/'run.json', report)
    for item in items:
        spec = item['spec']; name = spec['id']; w, h = spec['video']['width'], spec['video']['height']
        base = read(item['folder']/'candidate.json')['frames']
        v1 = read(V1/name/'candidate.json')['frames']; v2 = read(V2/name/'candidate.json')['frames']
        variants = [read(item['folder']/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']]
        frames, audit = fuse_candidates(base, v1, variants, w, h)
        tr = {k: trajectory(base, f, w, h) for k, f in [('v1', v1), ('v2', v2), ('v3', frames)]}
        assert not tr['v3']['new_reversals_strict']
        assert all(s['correction_step_px'] <= .5*s['baseline_step_px']+1e-5 for s in tr['v3']['steps'])
        admitted = set(audit['additional_image_admissions']) | {i for i,f in enumerate(v1) if f['offline_elbow_candidate']['applied']}
        for i, (a,b) in enumerate(zip(base, frames)):
            assert {k:v for k,v in b.items() if k not in ['landmarks','offline_elbow_temporal_v3']} == {k:v for k,v in a.items() if k!='landmarks'}
            if a['landmarks'] != b['landmarks']:
                assert i in admitted
                assert all(a['landmarks'][j] == b['landmarks'][j] for j in range(33) if j != 14)
                assert a['landmarks'][14][2:] == b['landmarks'][14][2:]
        target = OUT/name; target.mkdir()
        write(target/'candidate.json', dict(frames=frames, video=spec['video'],source_sha256=spec['sha256'],measurement_approved=False))
        write(target/'audit.json', audit); write(target/'trajectory.json', tr)
        summary = dict(id=name, frames=len(frames), changed_frames=audit['changed_frames'],
            additional_image_admissions=audit['additional_image_admissions'],
            max_added_step_px={k:v['max_added_step_px'] for k,v in tr.items()},
            new_reversals={k:v['new_reversals_strict'] for k,v in tr.items()},
            spatial_failures=audit['post_fusion_spatial_failures'])
        report['clips'].append(summary); write(OUT/'run.json', report)
        print(name, summary, flush=True)
        if name == 'side-arm':
            diagnostic=[]
            for i,f in enumerate(v2):
                a=f['offline_elbow_temporal']
                if not a['v1_admitted']: continue
                raw=np.array(a['raw_image_correction_px']);targetxy=np.array(a['smoothed_target_px']);final=np.array(a['final_correction_px'])
                diagnostic.append(dict(index=i,raw_norm=float(np.linalg.norm(raw)),after_filter_fade_norm=float(np.linalg.norm(targetxy)),
                    after_projection_norm=float(np.linalg.norm(final)),adjacent_rejected=[j for j in [i-1,i+1] if 0<=j<len(v1) and not v1[j]['offline_elbow_candidate']['applied']]))
            write(OUT/'v2-boundary-diagnosis.json',dict(frames=diagnostic,evidence=audit['evidence'],
                explanation='Rejected holes force zero correction; fade and baseline-relative projection reduce neighbouring corrections. V3 only changes isolated hole admission, not fade or projection.'))
    # All candidate coordinates are fixed before reading reference coordinates.
    spec=items[0]['spec']; w,h=spec['video']['width'],spec['video']['height']
    modelpaths={'baseline':items[0]['folder']/'candidate.json','v1':V1/'side-arm/candidate.json','v2':V2/'side-arm/candidate.json','v3':OUT/'side-arm/candidate.json'}
    models={k:read(p)['frames'] for k,p in modelpaths.items()}
    references={}
    for group,(path,template) in REFS.items():
        labels=read(path);validate(labels,read(template));rows=[]
        for ref in labels['frames']:
            i=ref['index']; row=dict(index=i,source_t=ref['source_t'],human_status=ref['status'],human_xy=ref['xy'],distance_px={})
            assert all(f[i]['t']==spec['times'][i] for f in models.values())
            if ref['status']=='visible':row['distance_px']={k:float(np.linalg.norm(np.array(f[i]['landmarks'][14][:2])*[w,h]-ref['xy'])) for k,f in models.items()}
            rows.append(row)
        subsets={'all':rows}
        if group=='boundary13':
            from scripts.elbow_boundary_review import GROUPS
            subsets.update({k:[r for r in rows if r['index'] in ids] for k,ids in GROUPS.items()})
        stats={}
        for key,rr in subsets.items():
            paired=[r for r in rr if r['distance_px']]
            stats[key]=dict(n=len(paired),mean_distance_px={k:float(np.mean([r['distance_px'][k] for r in paired])) if paired else None for k in models},
                v3_vs={k:dict(closer=sum(r['distance_px']['v3']<r['distance_px'][k]-1e-6 for r in paired),
                    farther=sum(r['distance_px']['v3']>r['distance_px'][k]+1e-6 for r in paired),
                    unchanged=sum(abs(r['distance_px']['v3']-r['distance_px'][k])<=1e-6 for r in paired)) for k in ['baseline','v1','v2']})
        references[group]=dict(human_review_sha256=digest(path),frames=rows,summary=stats)
    risks=[77,78,82,83,84,86]
    assert all(models['baseline'][i]['landmarks']==models['v3'][i]['landmarks'] for i in risks)
    for path,sha in hashes.items(): assert digest(ROOT/path)==sha
    verify_packet();verify_hashes(read(FREEZE))
    report.update(status='COMPLETED_OFFLINE_ONLY',references=references,known_risk_frames_unchanged=risks,
        input_hashes_verified=True,production_promoted=False,threshold_changed=False)
    write(OUT/'run.json',report)
    write(OUT/'output-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    for name,r in references.items():print(name,r['summary'],flush=True)


if __name__=='__main__':main()
