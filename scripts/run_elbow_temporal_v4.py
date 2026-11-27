"""Freeze V4 outer-boundary rules, run cached clips, then compare existing labels."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest
from scripts.run_elbow_candidate_experiment import specs
from scripts.run_elbow_temporal_v2 import trajectory
from scripts.run_elbow_temporal_v3 import REFS
from scripts.elbow_boundary_review import verify_packet,GROUPS
from scripts.evaluate_side_elbow_review import validate
from scripts.elbow_candidate_temporal_v4 import RULES,fuse_candidates

OUT=ROOT/'data/qa/elbow-candidate-v4'
OLD={k:ROOT/f'data/qa/elbow-candidate-{k}' for k in ['v1','v2','v3']}


def main():
    items=specs();verify_packet()
    for path,sha in read(OLD['v3']/'output-receipt.json')['assets'].items():assert digest(OLD['v3']/path)==sha
    paths=[Path(__file__),ROOT/'scripts/elbow_candidate_temporal_v4.py']
    paths += [ROOT/f'scripts/elbow_candidate_temporal_{v}.py' for v in ['v2','v3']]
    paths += [ROOT/'scripts/elbow_candidate_policy.py']
    paths += [p for pair in REFS.values() for p in pair]
    for item in items:
        name=item['spec']['id']
        paths += [item['folder']/'candidate.json',OLD['v1']/name/'pixel-quality.json']
        paths += [root/name/'candidate.json' for root in OLD.values()]
        paths += [item['folder']/f'rtmw-{v}.json' for v in ['original','padded','flipped']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    OUT.mkdir(exist_ok=False)
    write(OUT/'manifest.json',dict(status='REGISTERED_BEFORE_SINGLE_RUN',rules=RULES,input_sha256=hashes,
        human_labels_known=True,label_coordinates_not_policy_inputs=True,
        scope='Development on known slow teaching demonstration and cached control clips; not holdout'))
    report=dict(status='RUNNING',manifest_sha256=digest(OUT/'manifest.json'),clips=[])
    write(OUT/'run.json',report)
    for item in items:
        spec=item['spec'];name=spec['id'];w,h=spec['video']['width'],spec['video']['height']
        base=read(item['folder']/'candidate.json')['frames']
        previous={k:read(root/name/'candidate.json')['frames'] for k,root in OLD.items()}
        variants=[read(item['folder']/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']]
        q=read(OLD['v1']/name/'pixel-quality.json')
        frames,audit=fuse_candidates(base,previous['v1'],variants,q,w,h)
        tr={k:trajectory(base,f,w,h) for k,f in dict(previous,v4=frames).items()}
        assert not tr['v4']['new_reversals_strict']
        assert tr['v4']['max_added_step_px']<=max(0,tr['v3']['max_added_step_px'])+1e-8
        assert all(s['correction_step_px']<=.5*s['baseline_step_px']+1e-5 for s in tr['v4']['steps'])
        admitted={i for i,f in enumerate(previous['v3']) if f.get('offline_elbow_temporal_v3',{}).get('estimator_input_admitted')}
        admitted.update(audit['outer_image_admissions'])
        changed=[];v3diff=[]
        for i,(a,b,c) in enumerate(zip(base,frames,previous['v3'])):
            assert {k:v for k,v in b.items() if k not in ['landmarks','offline_elbow_temporal_v3','offline_elbow_temporal_v4']}=={k:v for k,v in a.items() if k!='landmarks'}
            if a['landmarks']!=b['landmarks']:
                assert i in admitted;changed.append(i)
                assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=14)
                assert a['landmarks'][14][2:]==b['landmarks'][14][2:]
                assert b['landmarks'][14][3]<.6
            if b['landmarks']!=c['landmarks']:v3diff.append(i)
        folder=OUT/name;folder.mkdir()
        write(folder/'candidate.json',dict(frames=frames,video=spec['video'],source_sha256=spec['sha256'],measurement_approved=False))
        write(folder/'audit.json',audit);write(folder/'trajectory.json',tr)
        summary=dict(id=name,frames=len(base),changed_frames=changed,different_from_v3=v3diff,
            outer_image_admissions=audit['outer_image_admissions'],blend=audit['blend'],
            max_added_step_px={k:v['max_added_step_px'] for k,v in tr.items()},
            new_reversals={k:v['new_reversals_strict'] for k,v in tr.items()})
        report['clips'].append(summary);write(OUT/'run.json',report)
        print(name,summary,flush=True)
    # Candidate outputs are fixed before any label coordinates are read.
    paths={'baseline':items[0]['folder']/'candidate.json',**{k:root/'side-arm/candidate.json' for k,root in OLD.items()},'v4':OUT/'side-arm/candidate.json'}
    models={k:read(p)['frames'] for k,p in paths.items()}
    refs={}
    for group,(path,template) in REFS.items():
        data=read(path);validate(data,read(template));rows=[]
        for ref in data['frames']:
            i=ref['index'];row=dict(index=i,source_t=ref['source_t'],human_status=ref['status'],human_xy=ref['xy'],distance_px={})
            if ref['status']=='visible':
                row['distance_px']={k:float(np.linalg.norm(np.array(f[i]['landmarks'][14][:2])*[ref['width'],ref['height']]-ref['xy'])) for k,f in models.items()}
            rows.append(row)
        subsets={'all':rows}
        if group=='boundary13':subsets.update({k:[r for r in rows if r['index'] in indices] for k,indices in GROUPS.items()})
        stats={}
        for key,rr in subsets.items():
            paired=[r for r in rr if r['distance_px']]
            stats[key]=dict(n=len(paired),mean_distance_px={k:float(np.mean([r['distance_px'][k] for r in paired])) if paired else None for k in models},
                v4_minus_v3_px=[dict(index=r['index'],delta=r['distance_px']['v4']-r['distance_px']['v3']) for r in paired])
        refs[group]=dict(frames=rows,summary=stats,human_review_sha256=digest(path))
    risks=[77,78,82,83,84,86]
    assert all(models['v4'][i]['landmarks']==models['baseline'][i]['landmarks'] for i in risks)
    for path,sha in hashes.items():assert digest(ROOT/path)==sha
    verify_packet();specs()
    report.update(status='COMPLETED_OFFLINE_ONLY',references=refs,known_risks_unchanged=risks,
        production_promoted=False,input_hashes_verified=True)
    write(OUT/'run.json',report)
    write(OUT/'output-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    for group,r in refs.items():print(group,r['summary'],flush=True)


if __name__=='__main__':main()
