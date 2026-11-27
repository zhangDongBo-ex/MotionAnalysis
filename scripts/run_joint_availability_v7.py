"""Frozen offline V7 development comparison; labels only enter the evaluator."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import html
import json
import shutil
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.validate_v5_occlusion import OUT as SOURCE,verify
from scripts.joint_availability_v6 import JOINT_MAP,gate_sequence
from scripts.joint_review_stability_v6 import stable_review
from scripts.joint_availability_v7 import RULES,annotate,frame_evidence_v7
from scripts.independent_review import validate_labels

OUT=ROOT/'data/qa/joint-availability-v7'
V6=ROOT/'data/qa/joint-availability-v6'
OLD=ROOT/'data/qa/joint-availability-v6-1'
HUMAN=OLD/'human-evaluation-b8c8adc80d64-8a0bda'
CN={11:'左肩',12:'右肩',13:'左肘',14:'右肘',15:'左腕',16:'右腕'}
VERSIONS=('v6_1','shoulder_only','v7')


def verify_prior():
    data=verify()
    for folder in (V6,OLD,HUMAN):
        for path,sha in read(folder/'receipt.json')['assets'].items():assert digest(folder/path)==sha,(folder,path)
    for folder,field in ((V6,'input_sha256'),(OLD,'code_sha256')):
        for path,sha in read(folder/'manifest.json')[field].items():assert digest(ROOT/path)==sha,path
    assert digest(V6/'receipt.json')==read(OLD/'manifest.json')['v6_receipt_sha256']
    validate_labels(read(HUMAN/'human-review.json'),read(OLD/'boundary-human-review/labels-template.json'))
    return data


def segments(frames,field,j):
    runs=[];key=str(j)
    for i,f in enumerate(frames):
        row=f[field][key]
        if row['review_available']:
            if runs and runs[-1][1]==i-1 and row['segment_id']==frames[i-1][field][key]['segment_id']:runs[-1][1]=i
            else:runs.append([i,i])
    return runs


def metrics(rows):
    result={}
    for v in VERSIONS:
        counts=Counter(r['human_status']+('_available' if r['available'][v] else '_hidden') for r in rows)
        result[v]=dict(counts=counts,visible_n=sum(r['human_status']=='visible' for r in rows),
            occluded_n=sum(r['human_status']=='occluded' for r in rows),uncertain_n=sum(r['human_status']=='uncertain' for r in rows),
            occluded_available=counts['occluded_available'],visible_hidden=counts['visible_hidden'],uncertain_available=counts['uncertain_available'])
    return result


def main():
    data=verify_prior();OUT.mkdir(exist_ok=False)
    files=[Path(__file__),ROOT/'scripts/joint_availability_v7.py',ROOT/'tests/test_joint_availability_v7.py',
        SOURCE/'dataset.json',V6/'receipt.json',OLD/'receipt.json',HUMAN/'receipt.json',HUMAN/'human-review.json',
        OLD/'boundary-human-review/labels-template.json']
    for s in data['clips']:
        files += [SOURCE/'comparison'/s['id']/n for n in ('v5.json','pixel-quality.json')]
        files += [SOURCE/'results'/s['id']/n for n in ('backward.json','rtmw-original.json','rtmw-padded.json','rtmw-flipped.json')]
        files += [OLD/s['id']/'frames.json']
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=hashes,
        scope='Development on two already inspected clips and already seen boundary labels; not held-out validation.',
        labels_seen_during_design=True,labels_enter_algorithm=False,coordinate_updates=False,production_promoted=False,
        ablation='Shoulder evidence changes only, with frozen V6 recovery and V6.1 short-run filtering.'))
    shutil.copyfile(HUMAN/'human-review.json',OUT/'human-review.json')
    models={};clips=[]
    for s in data['clips']:
        cid=s['id'];base=read(SOURCE/'comparison'/cid/'v5.json')['frames']
        variants=[read(SOURCE/'results'/cid/f'rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')]
        reverse=read(SOURCE/'results'/cid/'backward.json')['frames'];quality=read(SOURCE/'comparison'/cid/'pixel-quality.json')
        for v in variants+[reverse,base]:assert [f['t'] for f in v]==s['times']
        w,h=s['video']['width'],s['video']['height']
        # Match integer ROI slicing used by the frozen inference, not preview crop.
        cw=round(s['roi'][2]*w)-round(s['roi'][0]*w)
        frames,audit=annotate(base,variants,quality,reverse,w,h,cw)
        ev=[frame_evidence_v7(f,[v[i] for v in variants],quality[i],reverse[i],w,h,cw,shoulders_only=True) for i,f in enumerate(base)]
        masks,_=gate_sequence(ev,s['times']);ablation=deepcopy(base)
        for f,row in zip(ablation,masks):
            for j,r in row.items():r['review_xy']=f['landmarks'][int(j)][:2] if r['review_available'] else None
            f['joint_availability_v6']=row
        ablation,_=stable_review(ablation)
        old=read(OLD/cid/'frames.json')['frames']
        for a,b,c,d in zip(base,frames,old,ablation):assert a['landmarks']==b['landmarks']==c['landmarks']==d['landmarks']
        for f,a,o in zip(frames,ablation,old):
            f['joint_review_v6_1']=o['joint_review_v6_1']
            f['joint_shoulder_only']=a['joint_review_v6_1']
        joints={}
        for j in JOINT_MAP:
            runs=segments(frames,'joint_availability_v7',j);exceptions=[]
            for a,b in runs:
                rows=[f['joint_availability_v7'][str(j)] for f in frames[a:b+1]]
                assert all(r['evidence_supported'] and not r['measurement_approved'] for r in rows)
                assert all(frames[i]['t']-frames[i-1]['t']<=RULES['max_gap_seconds']+1e-5 for i in range(a+1,b+1))
                short=b-a+1<RULES['minimum_run_frames'] or frames[b]['t']-frames[a]['t']<RULES['minimum_run_seconds']-1e-5
                if short:
                    assert all(r['strong_exterior_evidence'] for r in rows)
                    exceptions.append([a,b])
            oldruns=segments(frames,'joint_review_v6_1',j)
            joints[str(j)]=dict(v6_1_segments=oldruns,v7_segments=runs,
                v6_1_available=sum(b-a+1 for a,b in oldruns),v7_available=sum(b-a+1 for a,b in runs),
                short_strong_runs=exceptions,coordinate_change_px=0.,cross_gap_edges_rendered=0)
        write(OUT/cid/'frames.json',dict(frames=frames,measurement_approved=False,source_sha256=s['sha256']))
        write(OUT/cid/'audit.json',audit)
        clips.append(dict(id=cid,frame_count=len(frames),joints=joints,coordinates_and_confidences_unchanged=True))
        models[cid]=frames
    labels=read(OUT/'human-review.json');rows=[]
    for f in labels['frames']:
        cid=f['clip_id'];i=f['frame_index'];pred=models[cid][i];s=next(x for x in data['clips'] if x['id']==cid)
        for key,human in f['joints'].items():
            j=int(key);masks={v:pred[field][key] for v,field in zip(VERSIONS,('joint_review_v6_1','joint_shoulder_only','joint_availability_v7'))}
            available={v:r['review_available'] for v,r in masks.items()};status=human['status']
            err=float(np.linalg.norm(np.array(pred['landmarks'][j][:2])*[s['video']['width'],s['video']['height']]-human['xy'])) if status=='visible' else None
            binary=status in ('visible','occluded');target=status=='visible'
            rows.append(dict(clip_id=cid,index=i,t=f['t'],joint=j,joint_name=CN[j],human_status=status,human_xy=human['xy'],
                available=available,reasons={v:r['reasons'] for v,r in masks.items()},coordinate_error_px=err,
                improvement=binary and available['v6_1']!=target and available['v7']==target,
                regression=binary and available['v6_1']==target and available['v7']!=target,
                remaining_conflict=binary and available['v7']!=target))
    assert len(rows)==108
    # Independently reproduce the previous 108-row comparison before reporting deltas.
    prior={(r['clip_id'],r['index'],r['joint']):r for r in read(HUMAN/'evaluation.json')['rows']}
    for r in rows:
        old=prior[(r['clip_id'],r['index'],r['joint'])]
        assert r['human_status']==old['human_status'] and r['available']['v6_1']==old['available']['v6_1']
    common=[r['coordinate_error_px'] for r in rows if r['human_status']=='visible' and all(r['available'].values())]
    report=dict(status='COMPLETED_DEVELOPMENT_ONLY',finished_utc=now(),manifest_sha256=digest(OUT/'manifest.json'),
        summary=metrics(rows),by_joint={str(j):metrics([r for r in rows if r['joint']==j]) for j in CN},
        by_clip={cid:metrics([r for r in rows if r['clip_id']==cid]) for cid in models},rows=rows,clips=clips,
        improvements=sum(r['improvement'] for r in rows),regressions=sum(r['regression'] for r in rows),
        common_visible_n=len(common),common_visible_mean_px=float(np.mean(common)) if common else None,
        production_promoted=False,measurement_approved=False,
        caveats=['Development on seen labels, not an independent accuracy estimate.',
            'Depth and model agreement are risk evidence, not proof of physical visibility.',
            'Single general reviewer; no verified coach qualification.',
            'Uncertain labels excluded from binary errors; sparse frames do not establish exact recovery time.',
            'All coordinates unchanged; restored points can have localization error; no coordinate-accuracy improvement.',
            'Reverse tracking and run filtering require future context; offline only.'])
    write(OUT/'evaluation.json',report)
    for path,sha in hashes.items():assert digest(ROOT/path)==sha,path
    verify_prior()
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*.json')}))
    print(json.dumps(dict(summary=report['summary'],improvements=report['improvements'],regressions=report['regressions'],
        conflicts=[r for r in rows if r['remaining_conflict']]),ensure_ascii=False))


if __name__=='__main__':main()
