"""Show raw same-frame model wrists and hand roots, including failed variants."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from render_pose_ablation import panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('observations',type=Path,nargs=3)
    p.add_argument('output',type=Path);p.add_argument('--frames',type=int,nargs='+',required=True)
    args=p.parse_args();variants=[json.loads(path.read_text(encoding='utf-8')) for path in args.observations]
    digest=hashlib.sha256(args.video.read_bytes()).hexdigest()
    if any(r['source_sha256']!=digest for r in variants):raise ValueError('Source mismatch')
    args.output.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(str(args.video));wanted=set(args.frames)
    try:
        for i in range(max(wanted)+1):
            ok,original=cap.read()
            if not ok:raise ValueError('Missing frame')
            if i not in wanted:continue
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            cells=[panel(original,None,t,'Original image',[650,380,1120,700])]
            for name,r in zip(('RTMW original','RTMW padded crop','RTMW flipped back'),variants):
                f=r['frames'][i]
                if abs(f['t']-t)>.0001:raise ValueError('Timestamp mismatch')
                image=original.copy()
                if f['keypoints']:
                    for wrist,root,label,color in [(9,91,'L',(255,180,60)),(10,112,'R',(230,100,255))]:
                        w=tuple(round(v) for v in f['keypoints'][wrist]);h=tuple(round(v) for v in f['keypoints'][root])
                        cv2.circle(image,w,5,color,2,cv2.LINE_AA)
                        cv2.drawMarker(image,h,(50,230,255),cv2.MARKER_CROSS,9,1)
                        cv2.putText(image,label,(w[0]+7,w[1]-5),0,.45,color,1,cv2.LINE_AA)
                cells.append(panel(image,None,t,name,[650,380,1120,700]))
            cv2.imwrite(str(args.output/f'raw-model-{i}.jpg'),np.hstack(cells))
    finally:cap.release()


if __name__=='__main__':main()
