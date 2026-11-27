"""Freeze revised admission criteria; compare cached guard and foreground proposals."""
from pathlib import Path
from copy import deepcopy
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.joint_availability_v7_6_1 import refine,RULES
from scripts.joint_review_stability_v7_1 import available_runs,is_short
BASE=ROOT/'data/qa/joint-availability-v7-6'
OUT=ROOT/'data/qa/joint-availability-v7-6-1'
FIELDS={'v7_6':'joint_review_v7_6','v7_6_1':'joint_review_v7_6_1'}


def metrics(rows):
    return {v:dict(visible_hidden=sum(r['human_status']=='visible' and not r['available'][v] for r in rows),
        occluded_shown=sum(r['human_status']=='occluded' and r['available'][v] for r in rows),uncertain_shown=sum(r['human_status']=='uncertain' and r['available'][v] for r in rows)) for v in FIELDS}


def main():
    for filename in ['receipt.json','export-receipt.json']:
        for p,h in read(BASE/filename)['assets'].items():assert digest(BASE/p)==h,p
    pointer=read(BASE/'current-human-reference.json');rp=ROOT/pointer['snapshot'];assert digest(rp)==pointer['snapshot_sha256']
    refs=read(rp)['rows'];assert len(refs)==187;data=read(BASE/'dataset.json')
    files=[Path(__file__),ROOT/'scripts/joint_availability_v7_6_1.py',ROOT/'tests/test_joint_availability_v7_6_1.py',BASE/'manifest.json',BASE/'evaluation.json',BASE/'current-human-reference.json',rp,BASE/'dataset.json']
    for s in data['clips']:
        files += [BASE/mode/s['id']/'frames.json' for mode in ['guard','foreground']]
        files.append(ROOT/s['path']);assert digest(ROOT/s['path'])==s['sha256']
    files+=list((ROOT/'scripts').glob('joint_*.py'));hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files}
    OUT.mkdir(exist_ok=False);write(OUT/'dataset.json',data)
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        prior_candidate_rejection='V7.6 foreground rejected at 76 transitions versus guard 75; preserved without rewriting.',
        revised_criteria_reason='The extra transition was a sustained 16-frame recovery, not a short flash. Total transition count alone cannot distinguish desired recovery from instability.',
        admission='No definite-label regressions; preserve existing guard output; no short shown runs; every newly shown point must have current-frame foreground evidence. Newly recovered runs remain provisional pending human review.',
        scope='187 labels and four clips already inspected; development comparison, not independent validation.',production_promoted=False))
    models={};changes=[];diagnostics=[];totals={v:0 for v in FIELDS};shorts=0
    for s in data['clips']:
        cid=s['id'];guard=read(BASE/'guard'/cid/'frames.json')['frames'];proposal=read(BASE/'foreground'/cid/'frames.json')['frames']
        fs,audit=refine(guard,proposal);models[cid]=fs;clip_trans={v:0 for v in FIELDS};runs={}
        for i,(a,b) in enumerate(zip(guard,fs)):
            for k,v in a.items():assert b[k]==v,(cid,i,k)
            for j in range(11,17):
                old=a['joint_review_v7_6'][str(j)];new=b['joint_review_v7_6_1'][str(j)]
                if j not in (13,14):assert old==new
                assert not new['measurement_approved']
                if old['review_available']!=new['review_available']:changes.append(dict(clip_id=cid,index=i,t=b['t'],joint=j,before=old['review_available'],after=new['review_available']))
                for v,field in FIELDS.items():
                    if i:clip_trans[v]+=b[field][str(j)]['review_available']!=fs[i-1][field][str(j)]['review_available']
        for j in (13,14):
            runs[str(j)]={v:available_runs(fs,field,j) for v,field in FIELDS.items()}
        for j in range(11,17):shorts+=sum(is_short(fs,a,b) for a,b in available_runs(fs,'joint_review_v7_6_1',j))
        for v in FIELDS:totals[v]+=clip_trans[v]
        diagnostics.append(dict(id=cid,frame_count=len(fs),transitions=clip_trans,elbow_runs=runs,audit=audit))
        write(OUT/cid/'frames.json',dict(frames=fs));write(OUT/cid/'audit.json',audit)
    rows=[]
    for original in refs:
        r=deepcopy(original);f=models[r['clip_id']][r['index']];key=str(r['joint'])
        r['available']={v:f[field][key]['review_available'] for v,field in FIELDS.items()};r.pop('outcome',None)
        known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
        r.update(gain=known and r['available']['v7_6']!=target and r['available']['v7_6_1']==target,regression=known and r['available']['v7_6']==target and r['available']['v7_6_1']!=target)
        r['candidate_reasons']=f['joint_review_v7_6_1'][key]['reasons'];rows.append(r)
    gains=sum(r['gain'] for r in rows);regressions=sum(r['regression'] for r in rows)
    eligible=bool(gains and not regressions and not shorts)
    window=[r for r in rows if r['clip_id']=='fitinspires-front-follow' and r['joint']==13 and 70<=r['index']<=79]
    assert len(window)==10 and all(r['available']['v7_6']==r['available']['v7_6_1'] for r in window)
    report=dict(status='PROVISIONAL_OFFLINE_CANDIDATE' if eligible else 'REJECTED_DEVELOPMENT_CANDIDATE',gains=gains,regressions=regressions,eligible_for_offline_candidate=eligible,
        summary=metrics(rows),by_subset={n:metrics([r for r in rows if r['clip_id'].startswith('fitinspires')==b]) for n,b in [('old142',False),('new45',True)]},
        transitions=totals,short_display_runs=shorts,changes=changes,rows=rows,clip_diagnostics=diagnostics,confirmed_left_elbow_boundary_retained=True,
        frame_count=sum(len(fs) for fs in models.values()),human_targets=len(rows),coordinates_unchanged=True,shoulder_wrist_records_unchanged=True,production_promoted=False,
        not_independent_validation=True,unlabelled_changes=sum(not any((r['clip_id'],r['index'],r['joint'])==(c['clip_id'],c['index'],c['joint']) for r in rows) for c in changes))
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    write(OUT/'evaluation.json',report);write(OUT/'receipt.json',dict(assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print('gains',gains,'regressions',regressions,'changes',len(changes),'unlabelled',report['unlabelled_changes'],'transitions',totals,'short',shorts,flush=True)


if __name__=='__main__':main()
