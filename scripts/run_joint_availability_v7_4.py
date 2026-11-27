"""Register V7.4 before execution; evaluate both frozen human batches separately."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import json
import shutil
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_3 import OUT as PREVIOUS,SOURCE,CN,read,write,digest,now,bool_runs
from scripts.evaluate_v7_3_target_review import verify,validate_labels,PACKET
from scripts.joint_availability_v7_4 import RULES,annotate
from scripts.joint_review_stability_v7_1 import available_runs,is_short
OUT=ROOT/'data/qa/joint-availability-v7-4'
HUMAN=PREVIOUS/'target-human-evaluation-8fb07838d299'
FIELDS={v:'joint_review_'+v for v in ('v6_1','v7_1','v7_2','v7_3','v7_4')}


def verify_inputs():
    data=verify()
    for name in ('receipt.json','final-receipt.json'):
        for p,h in read(HUMAN/name)['assets'].items():assert digest(HUMAN/p)==h,p
    e=read(HUMAN/'evaluation.json')
    assert digest(ROOT/'scripts/evaluate_v7_3_target_review.py')==e['evaluator_sha256']
    assert digest(HUMAN/'human-review.json')==e['human_review_sha256']
    validate_labels(read(HUMAN/'human-review.json'),read(PACKET/'labels-template.json'))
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
    files=[Path(__file__),ROOT/'scripts/joint_availability_v7_4.py',ROOT/'tests/test_joint_availability_v7_4.py',
        PREVIOUS/'receipt.json',PREVIOUS/'evaluation.json',PREVIOUS/'human-review-original.json',PREVIOUS/'human-review-targets.json',HUMAN/'receipt.json',HUMAN/'evaluation.json',HUMAN/'human-review.json']
    for s in data['clips']:
        files += [PREVIOUS/s['id']/'frames.json',SOURCE/'comparison'/s['id']/'pixel-quality.json']
        files += [SOURCE/'results'/s['id']/n for n in ('backward.json','rtmw-original.json','rtmw-padded.json','rtmw-flipped.json')]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,production_promoted=False,
        scope='Seen-video/seen-label development, not held-out validation. Labels never enter inference.',labels_enter_algorithm=False))
    shutil.copyfile(PREVIOUS/'human-review-original.json',OUT/'human-review-original.json')
    shutil.copyfile(HUMAN/'human-review.json',OUT/'human-review-targets.json')
    old_report=read(HUMAN/'evaluation.json');reference=old_report['combined_rows']
    identity=lambda r:(r['clip_id'],r['index'],r['joint'])
    assert len(reference)==len({identity(r) for r in reference})==142
    newkeys={identity(r) for r in old_report['rows']};assert len(newkeys)==17
    labelmap={identity(r):r['human_status'] for r in reference}
    shutil.copyfile(PREVIOUS/'human-review-targets.json',OUT/'human-review-prior-targets.json')
    models={};clips=[];boundaries=[]
    for s in data['clips']:
        cid=s['id'];old=read(PREVIOUS/cid/'frames.json')['frames']
        variants=[read(SOURCE/'results'/cid/f'rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')]
        reverse=read(SOURCE/'results'/cid/'backward.json')['frames'];quality=read(SOURCE/'comparison'/cid/'pixel-quality.json')
        w,h=s['video']['width'],s['video']['height'];cw=int(s['roi'][2]*w)-int(s['roi'][0]*w)
        frames,audit=annotate(old,variants,quality,reverse,w,h,cw);models[cid]=frames
        assert len(frames)==len(old)==s['frame_count']
        for a,b in zip(old,frames):
            for key,value in a.items():assert b[key]==value,(cid,key)
            for j in (13,14,15,16):assert b['joint_review_v7_4'][str(j)]==a['joint_review_v7_3'][str(j)],(cid,j)
            for j,r in b['joint_review_v7_4'].items():
                assert not r['measurement_approved'] and r['review_xy']==(b['landmarks'][int(j)][:2] if r['review_available'] else None)
                assert not r['review_available'] or r['evidence_supported']
        joints={}
        for j in CN:
            runs={v:available_runs(frames,field,j) for v,field in FIELDS.items()}
            assert not any(is_short(frames,a,b) for a,b in runs['v7_4'])
            before=[f[FIELDS['v7_3']][str(j)]['review_available'] for f in frames];after=[f[FIELDS['v7_4']][str(j)]['review_available'] for f in frames]
            gained=bool_runs([b and not a for a,b in zip(before,after)]);lost=bool_runs([a and not b for a,b in zip(before,after)])
            joints[str(j)]=dict(segments=runs,newly_shown=gained,newly_hidden=lost,
                available_counts={v:sum(b-a+1 for a,b in seq) for v,seq in runs.items()},
                transitions={v:sum(frames[i][field][str(j)]['review_available']!=frames[i-1][field][str(j)]['review_available'] for i in range(1,len(frames))) for v,field in FIELDS.items()})
            for kind,spans in (('newly_shown',gained),('newly_hidden',lost)):
                for a,b in spans:
                    indices=sorted({k for k in (a-1,a,a+1,b-1,b,b+1) if 0<=k<len(frames)})
                    points=[dict(index=i,t=frames[i]['t'],human_status=labelmap.get((cid,i,j)),
                        available={v:frames[i][field][str(j)]['review_available'] for v,field in FIELDS.items()},
                        reasons=frames[i][FIELDS['v7_4']][str(j)]['reasons']) for i in indices]
                    boundaries.append(dict(id=f'{cid}-{j}-{kind}-{a}',clip_id=cid,joint=j,kind=kind,interval=[a,b],window=indices,points=points,exact_boundary_human_confirmed=False))
        write(OUT/cid/'frames.json',dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
        write(OUT/cid/'audit.json',audit);clips.append(dict(id=cid,frame_count=len(frames),joints=joints,removed_runs=audit['removed_display_runs']))
    rows=[]
    for r in reference:
        row=deepcopy(r);f=models[r['clip_id']][r['index']];key=str(r['joint']);known=r['human_status'] in ('visible','occluded');expected=r['human_status']=='visible'
        for k in list(row):
            if k.startswith(('improvement','regression','retained_')) or k in ('raw_image','comparison_image'):row.pop(k)
        row['batch']='latest17' if identity(r) in newkeys else 'prior125'
        row['available']={v:f[field][key]['review_available'] for v,field in FIELDS.items()}
        row['reasons']={v:f[field][key]['reasons'] for v,field in FIELDS.items()}
        row['improvement_vs_v7_3']=known and row['available']['v7_3']!=expected and row['available']['v7_4']==expected
        row['regression_vs_v7_3']=known and row['available']['v7_3']==expected and row['available']['v7_4']!=expected
        row['remaining_conflict']=known and row['available']['v7_4']!=expected;rows.append(row)
    targets=[]
    for cid,j,indices in [('anazo-self-occlusion',11,range(50,55)),('anazo-self-occlusion',14,[135,144,*range(151,161)]),('botong-clear-occlusion',11,range(60,81))]:
        for i in indices:
            f=models[cid][i]
            targets.append(dict(clip_id=cid,index=i,joint=j,human_status=labelmap.get((cid,i,j)),
                available={v:f[field][str(j)]['review_available'] for v,field in FIELDS.items()},reasons=f[FIELDS['v7_4']][str(j)]['reasons']))
    report=dict(status='COMPLETED_OFFLINE_DEVELOPMENT',evaluated_utc=now(),summary=metrics(rows),rows=rows,clips=clips,targets=targets,
        by_batch={batch:metrics([r for r in rows if r['batch']==batch]) for batch in ('prior125','latest17')},
        by_joint={str(j):metrics([r for r in rows if r['joint']==j]) for j in CN},
        gains=sum(r['improvement_vs_v7_3'] for r in rows),regressions=sum(r['regression_vs_v7_3'] for r in rows),
        short_display_runs=0,coordinates_and_confidences_unchanged=True,production_promoted=False,measurement_approved=False,
        limits=['Seen-video/seen-label development, single general reviewer; no independent accuracy or coach certification.',
            'Latest review confirms elbow 153-156 visible; 157-160 remain uncertain. Repeated targets are counted once.',
            '135/144 have no human labels. Unlabelled changed boundaries remain unverified.',
            'Estimated depth/model agreement/adaptive margin are risk proxies, not physical visibility or calibrated uncertainty.',
            'No short runs does not prove absence of perceptual flicker. Offline future context required.'])
    write(OUT/'evaluation.json',report);write(OUT/'boundary-audit.json',dict(records=boundaries))
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    verify_inputs()
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    print(json.dumps(dict(summary=report['summary'],gains=report['gains'],regressions=report['regressions'],
        changes=[dict(id=c['id'],joints={j:dict(shown=r['newly_shown'],hidden=r['newly_hidden'],transitions=r['transitions']) for j,r in c['joints'].items()}) for c in clips]),ensure_ascii=False))


if __name__=='__main__':main()
