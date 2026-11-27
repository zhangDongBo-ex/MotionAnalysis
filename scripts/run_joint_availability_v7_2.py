"""Register V7.2 and compare frozen coordinates and labels on both development clips."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import shutil
import json
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_review_stability_v7_1 import OUT as PREVIOUS,V7,SOURCE,CN,verify_inputs as verify_v7,read,write,digest,now,bool_runs
from scripts.joint_review_stability_v7_1 import available_runs,is_short
from scripts.joint_availability_v7_2 import RULES,annotate

OUT=ROOT/'data/qa/joint-availability-v7-2'
FIELDS={'v6_1':'joint_review_v6_1','v7_1':'joint_review_v7_1','v7_2':'joint_review_v7_2'}


def verify_inputs():
    data=verify_v7()
    for name in ('receipt.json','export-receipt.json','visual-review-receipt.json'):
        for p,h in read(PREVIOUS/name)['assets'].items():assert digest(PREVIOUS/p)==h,p
    for p,h in read(PREVIOUS/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    assert digest(ROOT/'scripts/export_joint_review_stability_v7_1.py')==read(PREVIOUS/'export-manifest.json')['exporter_sha256']
    return data


def metrics(rows):
    out={}
    for v in FIELDS:
        c=Counter(r['human_status']+('_available' if r['available'][v] else '_hidden') for r in rows)
        out[v]=dict(counts=c,occluded_available=c['occluded_available'],visible_hidden=c['visible_hidden'],uncertain_available=c['uncertain_available'],
            visible_n=sum(r['human_status']=='visible' for r in rows),occluded_n=sum(r['human_status']=='occluded' for r in rows),uncertain_n=sum(r['human_status']=='uncertain' for r in rows))
    return out


def main():
    data=verify_inputs();OUT.mkdir(exist_ok=False)
    files=[Path(__file__),ROOT/'scripts/joint_availability_v7_2.py',ROOT/'tests/test_joint_availability_v7_2.py',
        PREVIOUS/'receipt.json',PREVIOUS/'export-receipt.json',PREVIOUS/'evaluation.json',PREVIOUS/'human-review.json']
    for s in data['clips']:
        files += [PREVIOUS/s['id']/'frames.json',SOURCE/'comparison'/s['id']/'pixel-quality.json']
        files += [SOURCE/'results'/s['id']/n for n in ('backward.json','rtmw-original.json','rtmw-padded.json','rtmw-flipped.json')]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,production_promoted=False,
        scope='Development on already-seen videos, labels and visual inspection; no held-out accuracy claim.',labels_enter_algorithm=False))
    shutil.copyfile(PREVIOUS/'human-review.json',OUT/'human-review.json');models={};clips=[];boundaries=[]
    old_report=read(PREVIOUS/'evaluation.json')
    labelmap={(r['clip_id'],r['index'],r['joint']):r['human_status'] for r in old_report['rows']}
    for s in data['clips']:
        cid=s['id'];old=read(PREVIOUS/cid/'frames.json')['frames']
        variants=[read(SOURCE/'results'/cid/f'rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')]
        reverse=read(SOURCE/'results'/cid/'backward.json')['frames'];quality=read(SOURCE/'comparison'/cid/'pixel-quality.json')
        w,h=s['video']['width'],s['video']['height'];cw=int(s['roi'][2]*w)-int(s['roi'][0]*w)
        frames,audit=annotate(old,variants,quality,reverse,w,h,cw);models[cid]=frames
        assert len(frames)==len(old)==s['frame_count']
        for a,b in zip(old,frames):
            assert a['t']==b['t'] and a['landmarks']==b['landmarks']
            for field in ('joint_review_v6_1','joint_availability_v7','joint_review_v7_1'):assert a[field]==b[field]
            for j,r in b['joint_review_v7_2'].items():
                assert not r['measurement_approved'] and r['review_xy']==(b['landmarks'][int(j)][:2] if r['review_available'] else None)
                assert not r['review_available'] or r['evidence_supported']
        joints={}
        for j in CN:
            runs={v:available_runs(frames,field,j) for v,field in FIELDS.items()}
            assert not any(is_short(frames,a,b) for a,b in runs['v7_2'])
            before=[f['joint_review_v7_1'][str(j)]['review_available'] for f in frames];after=[f['joint_review_v7_2'][str(j)]['review_available'] for f in frames]
            gained=bool_runs([b and not a for a,b in zip(before,after)]);lost=bool_runs([a and not b for a,b in zip(before,after)])
            joints[str(j)]=dict(segments=runs,newly_shown=gained,newly_hidden=lost,
                available_counts={v:sum(b-a+1 for a,b in seq) for v,seq in runs.items()},
                transitions={v:sum(frames[i][field][str(j)]['review_available']!=frames[i-1][field][str(j)]['review_available'] for i in range(1,len(frames))) for v,field in FIELDS.items()})
            for kind,spans in (('newly_shown',gained),('newly_hidden',lost)):
                for a,b in spans:
                    indices=sorted({k for k in (a-1,a,a+1,b-1,b,b+1) if 0<=k<len(frames)})
                    points=[]
                    for i in indices:
                        points.append(dict(index=i,t=frames[i]['t'],human_status=labelmap.get((cid,i,j)),
                            available={v:frames[i][field][str(j)]['review_available'] for v,field in FIELDS.items()},
                            reasons=frames[i]['joint_review_v7_2'][str(j)]['reasons']))
                    boundaries.append(dict(id=f'{cid}-{j}-{kind}-{a}',clip_id=cid,joint=j,kind=kind,interval=[a,b],window=indices,points=points,exact_boundary_human_confirmed=False))
        write(OUT/cid/'frames.json',dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
        write(OUT/cid/'audit.json',audit);clips.append(dict(id=cid,frame_count=len(frames),joints=joints,removed_runs=audit['removed_display_runs']))
    rows=[]
    for r in old_report['rows']:
        row=deepcopy(r);f=models[r['clip_id']][r['index']];key=str(r['joint']);known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
        row['available']={v:f[field][key]['review_available'] for v,field in FIELDS.items()}
        row['reasons']={v:f[field][key]['reasons'] for v,field in FIELDS.items()}
        row['improvement_vs_v7_1']=known and row['available']['v7_1']!=target and row['available']['v7_2']==target
        row['regression_vs_v7_1']=known and row['available']['v7_1']==target and row['available']['v7_2']!=target
        row['retained_improvement_vs_v6_1']=known and row['available']['v6_1']!=target and row['available']['v7_1']==target and row['available']['v7_2']==target
        for k in ('improvement','regression_vs_v7','remaining_conflict'):row.pop(k,None)
        row['remaining_conflict']=known and row['available']['v7_2']!=target;rows.append(row)
    targets=[dict(clip_id='anazo-self-occlusion',index=i,joint=14,
        available={v:models['anazo-self-occlusion'][i][field]['14']['review_available'] for v,field in FIELDS.items()},
        reasons=models['anazo-self-occlusion'][i]['joint_review_v7_2']['14']['reasons'],human_status=labelmap.get(('anazo-self-occlusion',i,14))) for i in (133,135,144,178)]
    report=dict(status='COMPLETED_OFFLINE_DEVELOPMENT',evaluated_utc=now(),summary=metrics(rows),rows=rows,clips=clips,targets=targets,
        by_joint={str(j):metrics([r for r in rows if r['joint']==j]) for j in CN},
        retained_prior_improvements=sum(r['retained_improvement_vs_v6_1'] for r in rows),
        gains=sum(r['improvement_vs_v7_1'] for r in rows),regressions=sum(r['regression_vs_v7_1'] for r in rows),
        short_display_runs=0,coordinates_and_confidences_unchanged=True,production_promoted=False,measurement_approved=False,
        limits=['Only original human labels are scored; uncertain excluded from binary errors.',
            '135 and 144 are visually suspected premature recovery, not human-labelled ground truth.',
            'Shoulder release in unlabelled frames is not a proven accuracy improvement.',
            'Estimated depth and model agreement are risk evidence, not measured physical visibility.',
            'Stability means no below-minimum display runs; does not prove no perceptual flicker.'])
    write(OUT/'evaluation.json',report);write(OUT/'boundary-audit.json',dict(records=boundaries))
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    verify_inputs()
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    print(json.dumps(dict(summary=report['summary'],retained=report['retained_prior_improvements'],gains=report['gains'],regressions=report['regressions'],targets=targets,
        changes=[dict(id=c['id'],joints={j:dict(shown=r['newly_shown'],hidden=r['newly_hidden'],transitions=r['transitions']) for j,r in c['joints'].items()}) for c in clips]),ensure_ascii=False))


if __name__=='__main__':main()
