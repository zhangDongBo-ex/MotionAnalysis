"""Frozen, single-run segmentation experiment; paired masks and raw metrics saved."""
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
from scripts.elbow_candidate_segmented_v5 import RULES,fuse_candidates

OUT=ROOT/'data/qa/elbow-candidate-v5'
V4=ROOT/'data/qa/elbow-candidate-v4'
V1=ROOT/'data/qa/elbow-candidate-v1'


def paired_trajectory(base,candidate,w,h,segments):
    raw=trajectory(base,candidate,w,h)
    edges={i for a,b in segments for i in range(a+1,b+1)}
    steps=[r for r in raw['steps'] if r['to_frame'] in edges]
    return dict(valid_edge_count=len(steps),max_added_step_px=max([r['added_step_px'] for r in steps]+[0.]),
        new_reversals=[i for i in raw['new_reversals_strict'] if i in edges and i+1 in edges],
        steps=steps,raw_all_edges=raw)


def main():
    items=specs();verify_packet()
    for name,sha in read(V4/'output-receipt.json')['assets'].items():assert digest(V4/name)==sha
    hashes=read(V4/'manifest.json')['input_sha256'].copy()
    paths=[Path(__file__),ROOT/'scripts/elbow_candidate_segmented_v5.py',V4/'run.json']
    paths += [V4/i['spec']['id']/'candidate.json' for i in items]
    for p in paths:hashes[str(p.relative_to(ROOT))]=digest(p)
    for path,sha in hashes.items():assert digest(ROOT/path)==sha,path
    OUT.mkdir(exist_ok=False)
    write(OUT/'manifest.json',dict(status='REGISTERED_BEFORE_SINGLE_RUN',rules=RULES,input_sha256=hashes,
        scope='Known development clips and labels; no independent accuracy claim',
        label_coordinates_not_policy_inputs=True,comparison='Shared segmentation mask applied to both V4 and V5; unmasked metrics retained'))
    report=dict(status='RUNNING',manifest_sha256=digest(OUT/'manifest.json'),clips=[])
    write(OUT/'run.json',report)
    for item in items:
        s=item['spec'];name=s['id'];w,h=s['video']['width'],s['video']['height']
        base=read(item['folder']/'candidate.json')['frames'];v1=read(V1/name/'candidate.json')['frames'];v4=read(V4/name/'candidate.json')['frames']
        variants=[read(item['folder']/f'rtmw-{n}.json')['frames'] for n in ['original','padded','flipped']]
        q=read(V1/name/'pixel-quality.json')
        frames,audit=fuse_candidates(base,v1,variants,q,v4,w,h)
        tr={k:paired_trajectory(base,f,w,h,audit['segments']) for k,f in [('v4',v4),('v5',frames)]}
        assert tr['v5']['max_added_step_px']<=tr['v4']['max_added_step_px']+1e-8
        assert not tr['v5']['new_reversals']
        assert all(r['correction_step_px']<=.5*r['baseline_step_px']+1e-5 for r in tr['v5']['steps'])
        changed=[]
        for i,(a,b,c) in enumerate(zip(base,frames,v4)):
            if b['landmarks']!=c['landmarks']:changed.append(i)
            assert {k:v for k,v in b.items() if k not in ['landmarks','offline_elbow_segment_v5']}=={k:v for k,v in c.items() if k!='landmarks'}
            if i in audit['invalid_frames']:
                assert b['landmarks']==c['landmarks'] and b['offline_elbow_segment_v5']['review_xy'] is None
            if a['landmarks']:
                assert all(a['landmarks'][j]==b['landmarks'][j] for j in range(33) if j!=14)
                assert a['landmarks'][14][2:]==b['landmarks'][14][2:]
        folder=OUT/name;folder.mkdir()
        write(folder/'candidate.json',dict(frames=frames,video=s['video'],source_sha256=s['sha256'],measurement_approved=False))
        write(folder/'audit.json',audit);write(folder/'trajectory.json',tr)
        summary=dict(id=name,frame_count=len(frames),review_valid_frames=len(frames)-len(audit['invalid_frames']),
            segments=audit['segments'],invalid_frames=audit['invalid_frames'],changed_from_v4=changed,
            valid_edges=tr['v5']['valid_edge_count'],max_added_step_px={k:v['max_added_step_px'] for k,v in tr.items()},
            raw_all_edges_max_added_step_px={k:v['raw_all_edges']['max_added_step_px'] for k,v in tr.items()},
            new_reversals={k:v['new_reversals'] for k,v in tr.items()},
            blends=[dict(start=a['start'],end=a['end'],weight=a['blend']['weight']) for a in audit['segment_audits']])
        report['clips'].append(summary);write(OUT/'run.json',report);print(summary,flush=True)
    models={'baseline':read(items[0]['folder']/'candidate.json')['frames'],
        'v4':read(V4/'side-arm/candidate.json')['frames'],'v5':read(OUT/'side-arm/candidate.json')['frames']}
    references={}
    for group,(path,template) in REFS.items():
        labels=read(path);validate(labels,read(template));rows=[]
        for ref in labels['frames']:
            i=ref['index'];valid=models['v5'][i]['offline_elbow_segment_v5']['review_valid']
            row=dict(index=i,source_t=ref['source_t'],human_xy=ref['xy'],human_status=ref['status'],shared_review_valid=valid,distance_px={})
            if ref['status']=='visible':row['distance_px']={k:float(np.linalg.norm(np.array(f[i]['landmarks'][14][:2])*[ref['width'],ref['height']]-ref['xy'])) for k,f in models.items()}
            rows.append(row)
        subsets={'all':rows}
        if group=='boundary13':subsets.update({k:[r for r in rows if r['index'] in ids] for k,ids in GROUPS.items()})
        stats={}
        for key,rr in subsets.items():
            paired=[r for r in rr if r['distance_px'] and r['shared_review_valid']]
            stats[key]=dict(n=len(paired),excluded_reference_indices=[r['index'] for r in rr if not r['shared_review_valid']],
                mean_distance_px={k:float(np.mean([r['distance_px'][k] for r in paired])) if paired else None for k in models})
        references[group]=dict(frames=rows,summary=stats,human_review_sha256=digest(path))
    for path,sha in hashes.items():assert digest(ROOT/path)==sha,path
    verify_packet();specs()
    report.update(status='COMPLETED_OFFLINE_ONLY',references=references,production_promoted=False,raw_invalid_coordinates_preserved=True)
    write(OUT/'run.json',report)
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    for name,r in references.items():print(name,r['summary'],flush=True)


if __name__=='__main__':main()
