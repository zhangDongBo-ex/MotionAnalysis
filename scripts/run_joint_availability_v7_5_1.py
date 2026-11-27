"""Evaluate sustained local-image entry after the first hypotheses exposed false releases."""
from pathlib import Path
from copy import deepcopy
import sys
import json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_4 import OUT as PREVIOUS,SOURCE,HUMAN,read,write,digest,now
from scripts.collect_shoulder_image_v7_5 import OUT as IMAGES,verify as verify_previous
from scripts.joint_availability_v7_5_1 import RULES,annotate
from scripts.joint_review_stability_v7_1 import available_runs,is_short

OUT=ROOT/'data/qa/joint-availability-v7-5-1'
FIELDS={'v7_4':'joint_review_v7_4','v7_5_1':'joint_review_v7_5_1'}


def verify():
    data=verify_previous()
    for p,h in read(IMAGES/'receipt.json')['assets'].items():assert digest(IMAGES/p)==h,p
    for p,h in read(IMAGES/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for name in ('receipt.json','final-receipt.json'):
        for p,h in read(HUMAN/name)['assets'].items():assert digest(HUMAN/p)==h,p
    return data


def score(rows):
    return {v:dict(visible_hidden=sum(r['human_status']=='visible' and not r['available'][v] for r in rows),
        occluded_available=sum(r['human_status']=='occluded' and r['available'][v] for r in rows),
        uncertain_available=sum(r['human_status']=='uncertain' and r['available'][v] for r in rows)) for v in FIELDS}


def main():
    data=verify();OUT.mkdir(exist_ok=False);reference=read(HUMAN/'evaluation.json')['combined_rows'];assert len(reference)==142
    inputs=[ROOT/'data/qa/joint-availability-v7-5/receipt.json',ROOT/'data/qa/joint-availability-v7-5/evaluation.json',Path(__file__),ROOT/'scripts/joint_availability_v7_5_1.py',ROOT/'tests/test_joint_availability_v7_5_1.py',
        IMAGES/'manifest.json',IMAGES/'receipt.json',HUMAN/'evaluation.json',PREVIOUS/'evaluation.json']
    for s in data['clips']:
        cid=s['id'];inputs += [PREVIOUS/cid/'frames.json',SOURCE/'comparison'/cid/'pixel-quality.json']
        inputs += [SOURCE/'results'/cid/n for n in ['backward.json','rtmw-original.json','rtmw-padded.json','rtmw-flipped.json']]
        inputs += [IMAGES/cid/(v+'.json') for v in ['upper','upper-flipped']]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in inputs}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        selection='Revision after V7.5 false releases: require continued local support through early entry; exit extension disabled. Thresholds unchanged. Require no labelled regression and preservation of existing displayed points.',
        scope='Seen development references, not independent validation.',production_promoted=False))
    results=[]
    for mode in RULES['modes']:
        models={};changes=[];transitions={v:0 for v in FIELDS};shorts=0
        for s in data['clips']:
            cid=s['id'];old=read(PREVIOUS/cid/'frames.json')['frames'];reverse=read(SOURCE/'results'/cid/'backward.json')['frames']
            variants=[read(SOURCE/'results'/cid/f'rtmw-{v}.json')['frames'] for v in ['original','padded','flipped']]
            local=[read(IMAGES/cid/(v+'.json'))['frames'] for v in ['upper','upper-flipped']]
            quality=read(SOURCE/'comparison'/cid/'pixel-quality.json');w,h=s['video']['width'],s['video']['height'];cw=int(s['roi'][2]*w)-int(s['roi'][0]*w)
            frames,audit=annotate(old,variants,quality,reverse,w,h,cw,local,mode);models[cid]=frames
            for i,(a,b) in enumerate(zip(old,frames)):
                for k,v in a.items():assert b[k]==v,(cid,i,k)
                for j in range(11,17):
                    x=a['joint_review_v7_4'][str(j)];y=b['joint_review_v7_5_1'][str(j)]
                    if j>=13:assert x==y
                    assert not y['measurement_approved']
                    if x['review_available']!=y['review_available']:changes.append(dict(clip_id=cid,index=i,joint=j,before=x['review_available'],after=y['review_available']))
                for j in range(11,17):
                    for v,field in FIELDS.items():
                        if i:transitions[v]+=b[field][str(j)]['review_available']!=frames[i-1][field][str(j)]['review_available']
            for j in range(11,17):shorts+=sum(is_short(frames,a,b) for a,b in available_runs(frames,'joint_review_v7_5_1',j))
            assert len(frames)==s['frame_count']
            write(OUT/mode/cid/'frames.json',dict(frames=frames));write(OUT/mode/cid/'audit.json',audit)
        rows=[]
        for r in reference:
            row=deepcopy(r);f=models[r['clip_id']][r['index']];j=str(r['joint'])
            for k in list(row):
                if k.startswith(('improvement','regression','retained_')) or k=='remaining_conflict':row.pop(k)
            row['available']={v:f[field][j]['review_available'] for v,field in FIELDS.items()}
            known=r['human_status'] in ('visible','occluded');target=r['human_status']=='visible'
            row['gain']=known and row['available']['v7_4']!=target and row['available']['v7_5_1']==target
            row['regression']=known and row['available']['v7_4']==target and row['available']['v7_5_1']!=target
            row['checks']=f['joint_availability_v7_5_1'][j]['checks'];row['reasons']=f['joint_review_v7_5_1'][j]['reasons']
            rows.append(row)
        gains=sum(r['gain'] for r in rows);regressions=sum(r['regression'] for r in rows)
        accepted=bool(gains and not regressions and not any(c['before'] and not c['after'] for c in changes) and not shorts)
        result=dict(mode=mode,summary=score(rows),gains=gains,regressions=regressions,changes=changes,transitions=transitions,short_display_runs=shorts,
            eligible_for_offline_candidate=accepted,rows=rows,coordinate_updates=False,all_elbow_wrist_outputs_identical=True)
        write(OUT/mode/'evaluation.json',result);results.append(result)
    eligible=[r for r in results if r['eligible_for_offline_candidate']]
    selected=max(eligible,key=lambda r:r['gains'])['mode'] if eligible else None
    write(OUT/'evaluation.json',dict(status='COMPLETED_OFFLINE_HYPOTHESES',selected_mode=selected,
        retained_policy='V7.4' if selected is None else 'V7.5.1 '+selected,unique_human_targets=142,frame_count=372,
        results=[{k:v for k,v in r.items() if k!='rows'} for r in results],production_promoted=False))
    for p,h in hashes.items():assert digest(ROOT/p)==h,p
    verify();write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print(json.dumps(dict(selected=selected,results=[{k:v for k,v in r.items() if k not in ['rows','changes']} for r in results]),ensure_ascii=False))


if __name__=='__main__':main()
