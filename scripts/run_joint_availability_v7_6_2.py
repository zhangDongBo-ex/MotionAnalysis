"""Registered entry/hold ablations against the latest 212-point reference."""
from pathlib import Path
from copy import deepcopy
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.joint_availability_v7_6_2 import RULES,refine
from scripts.joint_review_stability_v7_1 import available_runs,is_short
BASE=ROOT/'data/qa/joint-availability-v7-6-1';PROPOSAL=ROOT/'data/qa/joint-availability-v7-6'
OUT=ROOT/'data/qa/joint-availability-v7-6-2'
FIELDS={v:'joint_review_'+v for v in ('v7_6_1','v7_6_2')}


def metrics(rows):
    return {v:dict(visible_hidden=sum(r['human_status']=='visible' and not r['available'][v] for r in rows),occluded_shown=sum(r['human_status']=='occluded' and r['available'][v] for r in rows),
        uncertain_shown=sum(r['human_status']=='uncertain' and r['available'][v] for r in rows)) for v in FIELDS}


def main():
    for name in ['receipt.json','export-receipt.json']:
        for p,h in read(BASE/name)['assets'].items():assert digest(BASE/p)==h,p
    pointer=read(BASE/'current-human-reference.json');rp=ROOT/pointer['snapshot'];assert digest(rp)==pointer['snapshot_sha256']
    reference=read(rp);assert len(reference['rows'])==212 and not reference['unresolved_conflicts'];data=read(BASE/'dataset.json')
    files=[Path(__file__),ROOT/'tests/test_joint_availability_v7_6_2.py',rp,BASE/'current-human-reference.json',BASE/'dataset.json']+list((ROOT/'scripts').glob('joint_*.py'))
    loaded=[]
    for s in data['clips']:
        cid=s['id'];a=BASE/cid/'frames.json';p=PROPOSAL/'foreground'/cid/'frames.json'
        b=ROOT/('data/qa/joint-availability-v7-5-1-new-source-v1/results' if cid.startswith('fitinspires') else 'data/qa/independent-v5-occlusion-v1/results')/cid/'backward.json'
        files += [a,p,b,ROOT/s['path']];assert digest(ROOT/s['path'])==s['sha256']
        loaded.append((s,read(a)['frames'],read(p)['frames'],read(b)['frames']))
    hashes={p.relative_to(ROOT).as_posix():digest(p) for p in files};OUT.mkdir(exist_ok=False)
    write(OUT/'dataset.json',data);write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        criteria='No definite-label regressions, preserve all previous displays and confirmed left-elbow boundary, no short shown runs. Select most labelled gains; prefer fewer unlabelled changes on ties. All ablations retained.',
        scope='Seen clips and 212 known labels; development, not independent validation. No policy frame IDs or hand-picked inference windows.',production_promoted=False))
    results=[]
    for mode in RULES['modes']:
        models={};changes=[];transitions={v:0 for v in FIELDS};shorts=0;clip_diagnostics=[]
        for s,baseline,proposal,reverse in loaded:
            cid=s['id'];fs,audit=refine(baseline,proposal,reverse,mode);models[cid]=fs
            for i,(a,b) in enumerate(zip(baseline,fs)):
                for k,v in a.items():assert b[k]==v,(cid,i,k)
                for j in range(11,17):
                    key=str(j);before=a[FIELDS['v7_6_1']][key];after=b[FIELDS['v7_6_2']][key]
                    if j not in (13,14):assert before==after
                    assert not after['measurement_approved'] and (not before['review_available'] or after['review_available'])
                    if before['review_available']!=after['review_available']:changes.append(dict(clip_id=cid,index=i,t=b['t'],joint=j,before=before['review_available'],after=after['review_available']))
                    for v,field in FIELDS.items():
                        if i:transitions[v]+=b[field][key]['review_available']!=fs[i-1][field][key]['review_available']
            for j in range(11,17):shorts+=sum(is_short(fs,a,b) for a,b in available_runs(fs,FIELDS['v7_6_2'],j))
            clip_diagnostics.append(dict(id=cid,elbow_runs={str(j):{v:available_runs(fs,field,j) for v,field in FIELDS.items()} for j in (13,14)}))
            write(OUT/mode/cid/'frames.json',dict(frames=fs));write(OUT/mode/cid/'audit.json',audit)
        rows=[]
        for original in reference['rows']:
            r=deepcopy(original);f=models[r['clip_id']][r['index']];key=str(r['joint']);r.pop('outcome',None)
            r['available']={v:f[field][key]['review_available'] for v,field in FIELDS.items()};known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
            r.update(gain=known and r['available']['v7_6_1']!=target and r['available']['v7_6_2']==target,regression=known and r['available']['v7_6_1']==target and r['available']['v7_6_2']!=target)
            r['candidate_reasons']=f[FIELDS['v7_6_2']][key]['reasons'];rows.append(r)
        known_keys={(r['clip_id'],r['index'],r['joint']) for r in rows};unlabelled=[c for c in changes if (c['clip_id'],c['index'],c['joint']) not in known_keys]
        window=[r for r in rows if r['clip_id']=='fitinspires-front-follow' and r['joint']==13 and 70<=r['index']<=79]
        retained=len(window)==10 and all(r['available']['v7_6_1']==r['available']['v7_6_2'] for r in window)
        gains=sum(r['gain'] for r in rows);regressions=sum(r['regression'] for r in rows)
        result=dict(mode=mode,gains=gains,regressions=regressions,summary=metrics(rows),by_subset={n:metrics([r for r in rows if r['clip_id'].startswith('fitinspires')==b]) for n,b in [('old151',False),('new61',True)]},
            transitions=transitions,short_display_runs=shorts,changes=changes,unlabelled_changes=unlabelled,rows=rows,clip_diagnostics=clip_diagnostics,
            confirmed_left_elbow_boundary_retained=retained,eligible_for_offline_candidate=bool(gains and not regressions and not shorts and retained))
        write(OUT/mode/'evaluation.json',result);results.append(result)
        print(mode,'gains',gains,'regressions',regressions,'changes',len(changes),'unlabelled',len(unlabelled),'transitions',transitions,flush=True)
    eligible=[r for r in results if r['eligible_for_offline_candidate']];selected=max(eligible,key=lambda r:(r['gains'],-len(r['unlabelled_changes'])))['mode'] if eligible else None
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    write(OUT/'evaluation.json',dict(status='PROVISIONAL_OFFLINE_CANDIDATE' if selected else 'NO_ADMISSIBLE_CANDIDATE',selected_mode=selected,results=[{k:v for k,v in r.items() if k not in ('rows','changes','unlabelled_changes','clip_diagnostics')} for r in results],
        frame_count=527,human_targets=212,coordinates_unchanged=True,shoulder_wrist_records_unchanged=True,production_promoted=False))
    write(OUT/'receipt.json',dict(assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))


if __name__=='__main__':main()
