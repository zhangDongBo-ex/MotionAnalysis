"""Verify exported artifacts, timing, untouched policies, and paired comparisons."""
from pathlib import Path
import re
import sys
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.validate_v5_occlusion import OUT, DATASET, verify
from scripts.run_independent_validation import read, write, digest, now
from scripts.independent_review import validate_labels


def main():
    data=verify();run=read(OUT/'run.json');assessment=read(OUT/'assessment.json')
    assert run['status']=='COMPLETED_PENDING_HUMAN_REVIEW' and not run['production_promoted']
    preview=OUT/'preview';receipt=read(preview/'receipt.json')
    assert receipt['dataset_sha256']==digest(DATASET)
    assert receipt['run_sha256']==digest(OUT/'run.json')
    assert receipt['assessment_sha256']==digest(OUT/'assessment.json')
    assert receipt['exporter_sha256']==digest(ROOT/'scripts/export_v5_occlusion.py')
    outputs=read(OUT/'output-receipt.json')['assets']
    for root,entries in [(OUT,outputs),(preview,receipt['assets'])]:
        for path,sha in entries.items():assert digest(root/path)==sha,path
    packet=OUT/'human-review';template=read(packet/'labels-template.json')
    assert all(j['status']=='unreviewed' and j['xy'] is None for f in template['frames'] for j in f['joints'].values())
    try:
        validate_labels(template,template)
    except ValueError as error:
        assert 'Actual human review' in str(error)
    else:raise AssertionError('Blank labels must not count as human review')
    clips=[]
    for s,summary,a in zip(data['clips'],run['clips'],assessment['clips']):
        assert s['id']==summary['id']==a['id']
        count=s['frame_count'];frames={}
        frames['baseline']=read(OUT/'results'/s['id']/'candidate.json')['frames']
        for name in ('v4','v5'):frames[name]=read(OUT/'comparison'/s['id']/(name+'.json'))['frames']
        assert all(len(ff)==count and [f['t'] for f in ff]==s['times'] for ff in frames.values())
        changes={name:[i for i,(b,f) in enumerate(zip(frames['baseline'],ff)) if b['landmarks']!=f['landmarks']] for name,ff in frames.items() if name!='baseline'}
        assert changes==summary['changed_from_baseline']
        invalid={i for i,f in enumerate(frames['v5']) if not f['offline_elbow_segment_v5']['review_valid']}
        assert sorted(invalid)==summary['invalid_frames']==a['invalid_frames']
        valid={i for first,last in summary['segments'] for i in range(first,last+1)}
        assert valid==set(range(count))-invalid
        for i,(b,v4,v5) in enumerate(zip(frames['baseline'],frames['v4'],frames['v5'])):
            assert v5['offline_elbow_segment_v5']['measurement_approved'] is False
            if b['landmarks']:
                assert all(b['landmarks'][j]==v5['landmarks'][j] for j in range(33) if j!=14)
                assert b['landmarks'][14][2:]==v5['landmarks'][14][2:]
            else:assert v5['landmarks']==b['landmarks']
            if i in invalid:
                assert v5['landmarks']==v4['landmarks']
                assert v5['offline_elbow_segment_v5']['review_xy'] is None
        # Independent recomputation of added pixel displacement on identical edges.
        maxima={};rawmax={};edgecounts={}
        edges={i for first,last in summary['segments'] for i in range(first+1,last+1)}
        for name in ('v4','v5'):
            steps=[]
            for i in range(1,count):
                points=[frames[k][j]['landmarks'] for k in ('baseline',name) for j in (i-1,i)]
                if not all(points):continue
                xy=np.array([p[14][:2] for p in points])*[s['video']['width'],s['video']['height']]
                added=float(np.linalg.norm(xy[3]-xy[2])-np.linalg.norm(xy[1]-xy[0]))
                steps.append((i,added))
            maxima[name]=max([v for i,v in steps if i in edges]+[0.])
            rawmax[name]=max([v for i,v in steps]+[0.]);edgecounts[name]=sum(i in edges for i,v in steps)
            assert abs(maxima[name]-summary['matched_max_added_step_px'][name])<1e-6
            assert abs(rawmax[name]-summary['unmasked_max_added_step_px'][name])<1e-6
        decoded=[];refs={f['frame_index']:f for f in template['frames'] if f['clip_id']==s['id']}
        assert sorted(refs)==s['fixed_review_frames']
        for path,shape in [(ROOT/s['path'],(s['video']['height'],s['video']['width'])),(preview/s['id']/'comparison.mp4',(500,1440))]:
            cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);times=[]
            while True:
                ok,im=cap.read()
                if not ok:break
                i=len(times);times.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
                assert im.shape[:2]==shape
                if path==ROOT/s['path'] and i in refs:assert np.array_equal(im,cv2.imread(str(packet/refs[i]['image'])))
            cap.release()
            assert len(times)==count and abs(fps-s['video']['fps'])<1e-6
            assert np.allclose(times,np.arange(count)/fps,atol=.00001)
            decoded.append(dict(path=str(path.relative_to(ROOT)),count=count,fps=fps))
        assert a['human_accuracy_px'] is None and a['false_hide_rate'] is None
        clips.append(dict(id=s['id'],decoded=decoded,blind_images_verified=len(refs),
            same_mask_added_step_px=maxima,unmasked_added_step_px=rawmax,compared_edges=edgecounts,
            continuity_not_worse_than_v4=maxima['v5']<=maxima['v4']+1e-8,
            no_new_reversals=not summary['matched_new_reversals']['v5'],branch_coverage=a['branch_coverage'],
            human_accuracy_px=None,false_hide_rate=None))
    links=[]
    for ref in re.findall(r'(?:href|src)=[\"\x27]([^\"\x27]+)',(preview/'index.html').read_text(encoding='utf-8')):
        if ref.startswith(('https:','http:','data:','#')):continue
        assert (preview/ref).exists(),ref
        links.append(ref)
    write(OUT/'artifact-validation.json',dict(checked_utc=now(),status='ARTIFACTS_VERIFIED_HUMAN_ACCURACY_PENDING',
        verifier_sha256=digest(Path(__file__)),frozen_hashes_unchanged=True,
        output_hashes_checked=len(outputs),preview_hashes_checked=len(receipt['assets']),
        local_links_checked=len(links),pending_human_joints=sum(len(f['joints']) for f in template['frames']),
        blank_template_correctly_rejected=True,clips=clips,browser_playback_checked=False,
        visual_inspection='Recorded separately; this script does not claim visual or human review.',
        production_promoted=False,assessment_sha256=digest(OUT/'assessment.json'),preview_receipt_sha256=digest(preview/'receipt.json')))
    print('Verified',len(clips),'clips;',sum(s['frame_count'] for s in data['clips']),'source and preview frames;',len(outputs)+len(receipt['assets']),'output hashes')


if __name__=='__main__':main()
