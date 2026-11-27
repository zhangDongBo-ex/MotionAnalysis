"""Offline IMAGE-mode hand observations in pose-derived arm crops; no labels."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('pose',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--model',type=Path,default=Path('models/hand_landmarker.task'))
    args=p.parse_args();pose=json.loads(args.pose.read_text(encoding='utf-8'))
    cap=cv2.VideoCapture(str(args.video));rows=[];started=time.monotonic()
    options=mp.tasks.vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,num_hands=2,
        min_hand_detection_confidence=.5,min_hand_presence_confidence=.5)
    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
            for f in pose['frames']:
                ok,image=cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f['t'])>.0001:
                    raise ValueError('Full-clip exact source alignment required')
                h,w=image.shape[:2];record={'t':f['t'],'hands':[]};rows.append(record)
                if not f['landmarks']:continue
                xy=np.array(f['landmarks'])[:,:2]*[w,h]
                torso=np.linalg.norm((xy[11]+xy[12]-xy[23]-xy[24])/2)
                arm=xy[[13,14,15,16]]
                if not np.isfinite(arm).all() or not np.isfinite(torso) or torso<10:continue
                lo=np.maximum(0,np.floor(arm.min(axis=0)-.5*torso)).astype(int)
                hi=np.minimum([w,h],np.ceil(arm.max(axis=0)+.5*torso)).astype(int)
                x0,y0=lo;x1,y1=hi
                if min(hi-lo)<32:continue
                record['crop']=[int(v) for v in (x0,y0,x1,y1)]
                rgb=cv2.cvtColor(image[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
                result=detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
                for landmarks,handedness in zip(result.hand_landmarks,result.handedness):
                    record['hands'].append({'landmarks_px':[[q.x*(x1-x0)+x0,q.y*(y1-y0)+y0] for q in landmarks],
                        'handedness':handedness[0].category_name,'handedness_score':handedness[0].score})
    finally:cap.release()
    digest=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
    report={'source_sha256':digest(args.video),'pose_sha256':digest(args.pose),'model_sha256':digest(args.model),
        'model_url':'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
        'mediapipe_version':mp.__version__,'mode':'IMAGE','min_detection':.5,'min_presence':.5,
        'crop_rule':'bounding box of both pose elbows/wrists plus 0.5 torso on each side',
        'notice':'Handedness score is NOT wrist localization confidence. Candidate ordering is not persistent identity.',
        'elapsed_seconds':round(time.monotonic()-started,3),'frames':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'{len(rows)} frames, {report["elapsed_seconds"]} seconds')


if __name__=='__main__':main()
