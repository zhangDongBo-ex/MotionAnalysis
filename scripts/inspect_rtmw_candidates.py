"""Independent current-image whole-body/hand inference; never reads references."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'data/research-python'))
import cv2
import numpy as np
from rtmlib import RTMPose


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('pose',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model',type=Path,default=ROOT/'models/rtmw-x-384.onnx')
    p.add_argument('--variant',choices=['original','padded','flipped'],default='original')
    args=p.parse_args();source=json.loads(args.pose.read_text(encoding='utf-8'))
    detector=RTMPose(str(args.model),model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device='cpu')
    cap=cv2.VideoCapture(str(args.video));rows=[];started=time.monotonic()
    try:
        for i,frame in enumerate(source['frames']):
            ok,image=cap.read()
            if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-frame['t'])>.0001:
                raise ValueError('Full-clip exact source alignment required')
            row={'t':frame['t'],'keypoints':None,'scores':None};rows.append(row)
            if not frame['landmarks']:continue
            h,w=image.shape[:2];landmarks=np.array(frame['landmarks']);xy=landmarks[:,:2]*[w,h]
            visible=(landmarks[:,3]>=.6)&np.isfinite(xy).all(axis=1)
            if visible.sum()<8:continue
            lo=np.maximum(xy[visible].min(axis=0),[0,0]);hi=np.minimum(xy[visible].max(axis=0),[w,h])
            if args.variant=='padded':
                margin=(hi-lo)*.05;lo=np.maximum(lo-margin,[0,0]);hi=np.minimum(hi+margin,[w,h])
            bbox=np.r_[lo,hi].tolist()
            if min(hi-lo)<50:continue
            if args.variant=='flipped':
                flipped_box=[w-1-bbox[2],bbox[1],w-1-bbox[0],bbox[3]]
                points,scores=detector(cv2.flip(image,1),bboxes=[flipped_box])
                points[:,:,0]=w-1-points[:,:,0]
                # Body/feet/hand pairs used by the wrist validator. Face points
                # intentionally remain unlabelled in this mirrored diagnostic.
                permutation=list(range(133))
                for x,y in [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,20),(18,21),(19,22)]+[(91+j,112+j) for j in range(21)]:
                    permutation[x],permutation[y]=permutation[y],permutation[x]
                points=points[:,permutation];scores=scores[:,permutation]
            else:points,scores=detector(image,bboxes=[bbox])
            row.update(bbox=bbox,keypoints=points[0].tolist(),scores=scores[0].tolist())
            if (i+1)%24==0:print(f'{i+1}/{len(source["frames"])} frames',flush=True)
    finally:cap.release()
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report={'source_sha256':digest(args.video),'pose_sha256':digest(args.pose),'model_sha256':digest(args.model),
        'model_url':'https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip',
        'rtmlib_version':importlib.metadata.version('rtmlib'),'onnxruntime_version':importlib.metadata.version('onnxruntime'),
        'mode':'independent-image','model_input_size':[288,384],'keypoint_schema':'COCO WholeBody 133',
        'variant':args.variant,'face_indices_valid':args.variant!='flipped',
        'bbox_rule':'bbox of finite baseline pose points with confidence >= 0.6; RTMLib adds 1.25 padding',
        'notice':'SimCC scores are not calibrated probabilities or MediaPipe confidence. No temporal inputs or reference labels.',
        'elapsed_seconds':round(time.monotonic()-started,3),'frames':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'{len(rows)} frames, {report["elapsed_seconds"]} seconds')


if __name__=='__main__':main()
