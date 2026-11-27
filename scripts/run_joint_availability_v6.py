"""Register and evaluate V6 on the two now-development self-occlusion clips."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_v5_occlusion import OUT as SOURCE, verify
from scripts.run_independent_validation import read,write,digest,now
from scripts.joint_availability_v6 import RULES,JOINT_MAP,annotate

OUT=ROOT/'data/qa/joint-availability-v6'


def main():
    data=verify();OUT.mkdir(exist_ok=False)
    files=[SOURCE/'dataset.json',SOURCE/'run.json',ROOT/'scripts/joint_availability_v6.py',Path(__file__),ROOT/'tests/test_joint_availability_v6.py']
    for s in data['clips']:
        files += [SOURCE/'comparison'/s['id']/n for n in ['v5.json','pixel-quality.json']]
        files += [SOURCE/'results'/s['id']/f'rtmw-{n}.json' for n in ['original','padded','flipped']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        scope='Development validation on the same two previously inspected videos, not independent holdout accuracy.',
        human_coordinates_used=False,coordinate_updates=False,production_promoted=False))
    report=dict(status='RUNNING',clips=[],manifest_sha256=digest(OUT/'manifest.json'))
    write(OUT/'run.json',report)
    for s in data['clips']:
        base=read(SOURCE/'comparison'/s['id']/'v5.json')['frames']
        variants=[read(SOURCE/'results'/s['id']/f'rtmw-{n}.json')['frames'] for n in ['original','padded','flipped']]
        for v in variants:assert [f['t'] for f in v]==s['times']
        frames,events=annotate(base,variants,read(SOURCE/'comparison'/s['id']/'pixel-quality.json'),s['video']['width'],s['video']['height'])
        assert all(a['landmarks']==b['landmarks'] for a,b in zip(base,frames))
        joints={}
        for j in JOINT_MAP:
            rows=[f['joint_availability_v6'][str(j)] for f in frames]
            available=[i for i,r in enumerate(rows) if r['review_available']]
            segments=[]
            for i in available:
                if segments and i==segments[-1][1]+1 and rows[i]['segment_id']==rows[i-1]['segment_id']:segments[-1][1]=i
                else:segments.append([i,i])
            recoveries=[x for x in events if x['joint']==j and x['event']=='available']
            prior_loss=[x['index'] for x in events if x['joint']==j and x['event']=='exit']
            # Same coordinates on the same available edges => zero added motion.
            edges=[i for a,b in segments for i in range(a+1,b+1)]
            bridges=[]
            for a,b in zip(segments,segments[1:]):
                left,right=a[1],b[0]
                xy=lambda i:np.array(base[i]['landmarks'][j][:2])*[s['video']['width'],s['video']['height']]
                bridges.append(dict(last_available=left,next_available=right,
                    omitted_frames=right-left-1,endpoint_distance_px=float(np.linalg.norm(xy(right)-xy(left))),
                    rendered_edge=False,note='Endpoint separation across hidden interval; not an adjacent-frame jump.'))
            joints[str(j)]=dict(available_frames=len(available),unavailable_frames=len(rows)-len(available),segments=segments,
                reasons=dict(Counter(r for x in rows for r in x['reasons'])),
                initial_confirmation=recoveries[0] if recoveries else None,
                recoveries_after_exit=[x for x in recoveries if any(i<x['index'] for i in prior_loss)],
                exit_indices=prior_loss,undrawn_bridges=bridges,same_mask_edge_count=len(edges),
                same_mask_added_step_px=0. if edges else None,raw_all_edges_added_step_px=0.,
                visibility_accuracy=None,false_unavailable_rate=None)
        target=OUT/s['id'];write(target/'frames.json',dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
        write(target/'events.json',events)
        summary=dict(id=s['id'],frame_count=len(frames),coordinates_and_confidences_unchanged=True,joints=joints)
        report['clips'].append(summary);write(OUT/'run.json',report)
        print(s['id'],{j:dict(available=r['available_frames'],segments=r['segments'],recoveries=len(r['recoveries_after_exit'])) for j,r in joints.items()},flush=True)
    for path,sha in hashes.items():assert digest(ROOT/path)==sha
    verify()
    report.update(status='COMPLETED_DEVELOPMENT_ONLY',finished_utc=now(),production_promoted=False,
        visibility_accuracy=None,false_unavailable_rate=None)
    write(OUT/'run.json',report)
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))


if __name__=='__main__':main()
