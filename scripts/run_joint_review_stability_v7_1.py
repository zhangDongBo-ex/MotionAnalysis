"""Freeze V7.1 playback policy and audit the same two development videos."""
from pathlib import Path
from collections import Counter
from copy import deepcopy
import json
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7 import OUT as V7,SOURCE,OLD,CN,verify_prior,read,write,digest,now
from scripts.joint_review_stability_v7_1 import RULES,stable_review,available_runs,is_short

OUT=ROOT/'data/qa/joint-availability-v7-1'
FIELDS={'v6_1':'joint_review_v6_1','v7':'joint_availability_v7','v7_1':'joint_review_v7_1'}


def verify_inputs():
    data=verify_prior()
    for name in ('receipt.json','export-receipt.json'):
        for p,h in read(V7/name)['assets'].items():assert digest(V7/p)==h,p
    for p,h in read(V7/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    return data


def metrics(rows):
    result={}
    for v in FIELDS:
        counts=Counter(r['human_status']+('_available' if r['available'][v] else '_hidden') for r in rows)
        result[v]=dict(counts=counts,occluded_available=counts['occluded_available'],visible_hidden=counts['visible_hidden'],
            uncertain_available=counts['uncertain_available'],occluded_n=sum(r['human_status']=='occluded' for r in rows),
            visible_n=sum(r['human_status']=='visible' for r in rows),uncertain_n=sum(r['human_status']=='uncertain' for r in rows))
    return result


def bool_runs(values):
    runs=[]
    for i,v in enumerate(values):
        if v:
            if runs and runs[-1][1]==i-1:runs[-1][1]=i
            else:runs.append([i,i])
    return runs


def boundaries(cid,frames,removed,labelmap):
    records=[]
    def record(kind,j,i,window,**extra):
        indices=sorted(set(k for k in window if 0<=k<len(frames)))
        points=[]
        for k in indices:
            row=frames[k]['joint_review_v7_1'][str(j)]
            points.append(dict(index=k,t=frames[k]['t'],available={v:frames[k][field][str(j)]['review_available'] for v,field in FIELDS.items()},
                human_status=labelmap.get((cid,k,j)),reasons=row['reasons'],evidence_supported=row['evidence_supported']))
        records.append(dict(id=f'{cid}-{kind}-{j}-{i}',clip_id=cid,kind=kind,joint=j,index=i,window=indices,points=points,
            exact_boundary_human_confirmed=False,**extra))
    for j in CN:
        old=[f['joint_review_v6_1'][str(j)]['review_available'] for f in frames]
        new=[f['joint_review_v7_1'][str(j)]['review_available'] for f in frames]
        if j in (11,12):
            for a,b in bool_runs([x and not y for x,y in zip(old,new)]):
                record('additional_shoulder_hiding',j,a,(a-1,a,a+1,b-1,b,b+1),interval=[a,b])
            # Include reappearance, not just additional hidden intervals.
            for i in range(1,len(frames)):
                if new[i] and not new[i-1] and (old[i-1],old[i])!=(new[i-1],new[i]):record('shoulder_recovery',j,i,(i-1,i,i+1))
        else:
            for i in range(1,len(frames)):
                if new[i]!=new[i-1] and (old[i-1],old[i])!=(new[i-1],new[i]):
                    record('limb_recovery' if new[i] else 'limb_exit',j,i,(i-1,i,i+1))
    for run in removed:
        a,b=run['start'],run['end'];record('suppressed_short_run',run['joint'],a,range(a-1,b+2),interval=[a,b])
    return records


def main():
    data=verify_inputs();OUT.mkdir(exist_ok=False)
    files=[Path(__file__),ROOT/'scripts/joint_review_stability_v7_1.py',ROOT/'tests/test_joint_review_stability_v7_1.py',
        V7/'receipt.json',V7/'export-receipt.json',V7/'human-review.json',V7/'evaluation.json']
    files += [V7/s['id']/'frames.json' for s in data['clips']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        scope='Seen videos and human labels; development regression only, not independent validation.',
        labels_used_by_filter=False,production_promoted=False))
    shutil.copyfile(V7/'human-review.json',OUT/'human-review.json')
    human=read(OUT/'human-review.json');labelmap={(f['clip_id'],f['frame_index'],int(j)):r['status'] for f in human['frames'] for j,r in f['joints'].items()}
    models={};clips=[];audit=[]
    for s in data['clips']:
        cid=s['id'];original=read(V7/cid/'frames.json')['frames'];frames,removed=stable_review(original);models[cid]=frames
        assert len(frames)==s['frame_count']
        for a,b in zip(original,frames):
            assert a['landmarks']==b['landmarks'] and a['t']==b['t'] and a['joint_availability_v7']==b['joint_availability_v7']
            for j,r in b['joint_review_v7_1'].items():
                assert not r['review_available'] or a['joint_availability_v7'][j]['review_available']
                assert r['review_xy']==(b['landmarks'][int(j)][:2] if r['review_available'] else None)
                assert not r['measurement_approved']
        joints={}
        for j in CN:
            runs={v:available_runs(frames,field,j) for v,field in FIELDS.items()}
            assert not any(is_short(frames,a,b) for a,b in runs['v7_1'])
            joints[str(j)]=dict(segments=runs,short_runs={v:[r for r in seq if is_short(frames,*r)] for v,seq in runs.items()},
                available_counts={v:sum(b-a+1 for a,b in seq) for v,seq in runs.items()},
                transitions={v:sum(frames[i][field][str(j)]['review_available']!=frames[i-1][field][str(j)]['review_available'] for i in range(1,len(frames))) for v,field in FIELDS.items()})
        write(OUT/cid/'frames.json',dict(frames=frames,source_sha256=s['sha256'],measurement_approved=False))
        clips.append(dict(id=cid,frame_count=len(frames),removed_runs=removed,joints=joints))
        audit += boundaries(cid,frames,removed,labelmap)
    rows=[]
    for r in read(V7/'evaluation.json')['rows']:
        row=deepcopy(r);f=models[r['clip_id']][r['index']];key=str(r['joint'])
        row['available']={v:f[field][key]['review_available'] for v,field in FIELDS.items()}
        row['reasons']={v:f[field][key]['reasons'] for v,field in FIELDS.items()}
        known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
        row['improvement']=known and row['available']['v6_1']!=target and row['available']['v7_1']==target
        row['regression_vs_v7']=known and row['available']['v7']==target and row['available']['v7_1']!=target
        row['remaining_conflict']=known and row['available']['v7_1']!=target
        row.pop('regression',None);rows.append(row)
    report=dict(status='COMPLETED_OFFLINE_DEVELOPMENT',evaluated_utc=now(),summary=metrics(rows),rows=rows,clips=clips,
        by_joint={str(j):metrics([r for r in rows if r['joint']==j]) for j in CN},
        retained_v7_improvements=sum(r['improvement'] for r in rows),regressions_vs_v7=sum(r['regression_vs_v7'] for r in rows),
        short_runs_before=sum(len(j['short_runs']['v7']) for c in clips for j in c['joints'].values()),
        short_runs_after=sum(len(j['short_runs']['v7_1']) for c in clips for j in c['joints'].values()),
        coordinate_updates=False,production_promoted=False,measurement_approved=False,
        limits=['No claim of zero perceptual flicker: this removes runs below the frozen minimum only.',
            'Existing sparse human labels cannot confirm exact new shoulder hiding and recovery times.',
            'V7 evidence retained separately; final playback mask, not retained evidence, is scored.',
            'Uncertain labels excluded from binary errors; no new human annotation or coach endorsement.'])
    write(OUT/'boundary-audit.json',dict(records=audit,selection='All extra shoulder-hidden interval edges and changed limb/shoulder transitions vs V6.1, plus all suppressed V7 short runs.',
        unresolved_exact_boundary_count=len(audit),human_labels_unchanged=True))
    write(OUT/'evaluation.json',report)
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    verify_inputs()
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    print(json.dumps(dict(summary=report['summary'],retained=report['retained_v7_improvements'],regressions=report['regressions_vs_v7'],
        short_runs=[report['short_runs_before'],report['short_runs_after']],boundaries=len(audit)),ensure_ascii=False))


if __name__=='__main__':main()
