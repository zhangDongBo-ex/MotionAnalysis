"""Freeze and compare three elbow-only hypotheses over all four cached clips."""
from pathlib import Path
from copy import deepcopy
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.joint_availability_v7_6 import RULES,annotate
from scripts.joint_review_stability_v7_1 import available_runs,is_short
from scripts.validate_joint_new_source_v7_5_1 import verify as verify_new

OUT=ROOT/'data/qa/joint-availability-v7-6'
OLD=ROOT/'data/qa/joint-availability-v7-5-1'
NEW=ROOT/'data/qa/joint-availability-v7-5-1-new-source-v1'
SOURCE=ROOT/'data/qa/independent-v5-occlusion-v1'


def inputs():
    verify_new();pointer=read(OLD/'current-human-reference.json');ref=ROOT/pointer['snapshot'];assert digest(ref)==pointer['snapshot_sha256']
    reference=read(ref);assert not reference['unresolved_conflicts'];files=[ref,OLD/'current-human-reference.json',Path(__file__),ROOT/'scripts/joint_availability_v7_6.py']
    loaded=[]
    for is_new,dataset in [(False,SOURCE/'dataset.json'),(True,NEW/'dataset.json')]:
        files.append(dataset)
        for spec in read(dataset)['clips']:
            s=deepcopy(spec);cid=s['id'];base=NEW/'results'/cid if is_new else SOURCE/'results'/cid
            prediction=base/'frames.json' if is_new else OLD/'entry'/cid/'frames.json'
            imagebase=base if is_new else ROOT/'data/qa/shoulder-image-evidence-v7-5'/cid
            pixel=base/'pixel-quality.json' if is_new else SOURCE/'comparison'/cid/'pixel-quality.json'
            variants=[base/('rtmw-'+v+'.json') for v in ['original','padded','flipped']]
            local=[imagebase/(v+'.json') for v in ['upper','upper-flipped']]
            back=base/'backward.json';files += [prediction,pixel,back,ROOT/s['path']]+variants+local
            assert digest(ROOT/s['path'])==s['sha256']
            loaded.append(dict(spec=s,is_new=is_new,frames=read(prediction)['frames'],variants=[read(p)['frames'] for p in variants],local=[read(p)['frames'] for p in local],quality=read(pixel),reverse=read(back)['frames']))
    # Preserve every original implementation dependency.
    files+=list((ROOT/'scripts').glob('joint_*.py'))
    return loaded,reference['rows'],{p.relative_to(ROOT).as_posix():digest(p) for p in files}


def score(rows):
    return {v:dict(visible_hidden=sum(r['human_status']=='visible' and not r['available'][v] for r in rows),
        occluded_shown=sum(r['human_status']=='occluded' and r['available'][v] for r in rows),
        uncertain_shown=sum(r['human_status']=='uncertain' and r['available'][v] for r in rows)) for v in ['v7_5_1','v7_6']}


def main():
    loaded,reference,hashes=inputs();OUT.mkdir(exist_ok=False)
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,selection='No definite-label regressions, no short shown runs, no added total display transitions; prefer more confirmed gains. All candidates archived.',
        scope='All four clips and 178 references are now development data; no held-out generalization claim.',coordinates_changed=False,production_promoted=False))
    write(OUT/'dataset.json',dict(clips=[x['spec'] for x in loaded]));results=[]
    for mode in RULES['modes']:
        models={};changes=[];transitions={v:0 for v in ['v7_5_1','v7_6']};shorts=0
        for x in loaded:
            s=x['spec'];cid=s['id'];w,h=s['video']['width'],s['video']['height'];cw=int(s['roi'][2]*w)-int(s['roi'][0]*w)
            fs,audit=annotate(x['frames'],x['variants'],x['quality'],x['reverse'],w,h,cw,x['local'],mode);models[cid]=fs
            for i,(a,b) in enumerate(zip(x['frames'],fs)):
                for k,v in a.items():assert b[k]==v,(cid,i,k)
                for j in range(11,17):
                    key=str(j);before=a['joint_review_v7_5_1'][key];after=b['joint_review_v7_6'][key]
                    if j not in (13,14):assert before==after
                    assert after['measurement_approved'] is False
                    if before['review_available']!=after['review_available']:changes.append(dict(clip_id=cid,index=i,t=b['t'],joint=j,before=before['review_available'],after=after['review_available']))
                    for v in transitions:
                        if i:transitions[v]+=b['joint_review_'+v][key]['review_available']!=fs[i-1]['joint_review_'+v][key]['review_available']
            for j in range(11,17):shorts+=sum(is_short(fs,a,b) for a,b in available_runs(fs,'joint_review_v7_6',j))
            write(OUT/mode/cid/'frames.json',dict(frames=fs));write(OUT/mode/cid/'audit.json',audit)
        rows=[]
        for r in reference:
            row=deepcopy(r);f=models[r['clip_id']][r['index']];j=str(r['joint'])
            row['available']={v:f['joint_review_'+v][j]['review_available'] for v in transitions};row.pop('outcome',None)
            known=r['human_status'] in ['visible','occluded'];target=r['human_status']=='visible'
            row.update(gain=known and row['available']['v7_5_1']!=target and row['available']['v7_6']==target,
                regression=known and row['available']['v7_5_1']==target and row['available']['v7_6']!=target,
                candidate_reasons=f['joint_review_v7_6'][j]['reasons'],candidate_adjustments=f['joint_review_v7_6'][j]['evidence_adjustments'])
            rows.append(row)
        gains=sum(r['gain'] for r in rows);regressions=sum(r['regression'] for r in rows)
        eligible=bool(gains and not regressions and not shorts and transitions['v7_6']<=transitions['v7_5_1'])
        result=dict(mode=mode,summary=score(rows),by_subset={k:score([r for r in rows if r['clip_id'].startswith('fitinspires')==is_new]) for k,is_new in [('old142',False),('new36',True)]},
            gains=gains,regressions=regressions,transitions=transitions,short_display_runs=shorts,eligible_for_offline_candidate=eligible,changes=changes,rows=rows)
        write(OUT/mode/'evaluation.json',result);results.append(result)
        print(mode,'gains',gains,'regressions',regressions,'transitions',transitions,'changes',len(changes),'eligible',eligible,flush=True)
    eligible=[r for r in results if r['eligible_for_offline_candidate']];selected=max(eligible,key=lambda r:r['gains'])['mode'] if eligible else None
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    write(OUT/'evaluation.json',dict(status='COMPLETED_DEVELOPMENT_COMPARISON',selected_mode=selected,results=[{k:v for k,v in r.items() if k not in ['rows','changes']} for r in results],
        human_targets=178,clip_frames=sum(len(x['frames']) for x in loaded),shoulder_wrist_records_unchanged=True,coordinates_unchanged=True,production_promoted=False))
    write(OUT/'receipt.json',dict(assets={p.relative_to(OUT).as_posix():digest(p) for p in OUT.rglob('*') if p.is_file()}))


if __name__=='__main__':main()
