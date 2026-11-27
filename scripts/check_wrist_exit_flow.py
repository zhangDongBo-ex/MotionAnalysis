"""Record one-step LK flow evidence at detected wrist-repair exits; never apply it."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('baseline',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();base=json.loads(args.baseline.read_text(encoding='utf-8'))
    wrist=16 if base['hand']=='right' else 15
    cap=cv2.VideoCapture(str(args.video));previous=None;rows=[]
    try:
        for i,f in enumerate(base['frames']):
            ok,image=cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f['t'])>.0001:raise ValueError('Source alignment mismatch')
            gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY);h,w=gray.shape
            if i and base['frames'][i-1].get('wrist_refinement',{}).get('applied') and f.get('wrist_refinement',{}).get('reason')=='hands_too_close':
                center=np.array(base['frames'][i-1]['landmarks'][wrist][:2])*[w,h]
                offsets=np.array([(x,y) for x in (-12,-6,0,6,12) for y in (-12,-6,0,6,12)])
                a=(center+offsets).astype(np.float32).reshape(-1,1,2)
                options={'winSize':(21,21),'maxLevel':3,'criteria':(3,30,.01)}
                b,s,_=cv2.calcOpticalFlowPyrLK(previous,gray,a,None,**options)
                c,s2,_=cv2.calcOpticalFlowPyrLK(gray,previous,b,None,**options)
                fb=np.linalg.norm(c-a,axis=2).ravel();valid=(s.ravel()>0)&(s2.ravel()>0)&np.isfinite(fb)&(fb<2)
                rows.append({'frame_index':i,'t':f['t'],'seed_px':center.tolist(),'grid_points':len(a),
                    'valid_fb_under_2px':int(valid.sum()),'median_fb_px':float(np.median(fb)),
                    'accepted':bool(valid.mean()>=.6),'notice':'Cycle consistency is necessary, not proof of wrist identity.'})
            previous=gray
    finally:cap.release()
    args.output.write_text(json.dumps({'rows':rows,'opencv_version':cv2.__version__,
        'source_sha256':hashlib.sha256(args.video.read_bytes()).hexdigest(),
        'baseline_sha256':hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'parameters':{'window':21,'pyramid_levels':3,'grid_radius':12,'grid_spacing':6,'fb_max_px':2,'min_support_fraction':.6}},indent=2),encoding='utf-8')
    print(json.dumps(rows))


if __name__=='__main__':main()
