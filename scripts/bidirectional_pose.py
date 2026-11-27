"""Offline forward/backward pose experiment; original times remain unchanged."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time
import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import store
from backend.metrics import measure


def fuse_frames(forward, backward):
    """Equal two-direction XY mean, only when both observations are supported.

    No labels, time-window selection, gap filling or future sample replacement.
    Confidence is the minimum and Z remains forward: this is a 2D experiment.
    """
    if len(forward)!=len(backward): raise ValueError('Frame count mismatch')
    merged=[]
    for a,b in zip(forward,backward):
        if a['t']!=b['t']: raise ValueError('Timestamp mismatch')
        out={'t':a['t'],'landmarks':deepcopy(a['landmarks']),'fusion_joints':[]}
        if a['landmarks'] and b['landmarks']:
            for i,(p,q) in enumerate(zip(a['landmarks'],b['landmarks'])):
                if min(p[3],q[3])>=.6 and np.isfinite(p+q).all():
                    out['landmarks'][i][:2]=[round((p[k]+q[k])/2,5) for k in (0,1)]
                    out['landmarks'][i][3]=min(p[3],q[3])
                    out['fusion_joints'].append(i)
        merged.append(out)
    return merged


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('session_id');p.add_argument('forward',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args();session=store.session_by_id(args.session_id)
    fwd=json.loads(args.forward.read_text(encoding='utf-8'));video=session['video'];roi=fwd['roi']
    cap=cv2.VideoCapture(str(store.DATA/session['id']/'video.mp4'))
    x0,y0,x1,y1=[int(n*s) for n,s in zip(roi,[video['width'],video['height']]*2)]
    options=mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(store.MODELS/'pose_landmarker_heavy.task')),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,num_poses=1,min_pose_detection_confidence=.5,
        min_pose_presence_confidence=.5,min_tracking_confidence=.5)
    started=time.monotonic();back=[];last_stamp=-1;end=fwd['frames'][-1]['t']
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            for target in reversed(fwd['frames']):
                cap.set(cv2.CAP_PROP_POS_MSEC,target['t']*1000);ok,frame=cap.read()
                if not ok or abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-target['t'])>.0001:
                    raise ValueError('Reverse decode did not return the exact source timestamp')
                stamp=max(last_stamp+1,round((end-target['t'])*1000));last_stamp=stamp
                rgb=cv2.cvtColor(frame[y0:y1,x0:x1],cv2.COLOR_BGR2RGB)
                detection=detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb),stamp)
                points=None
                if detection.pose_landmarks:
                    points=[[round((q.x*(x1-x0)+x0)/video['width'],5),round((q.y*(y1-y0)+y0)/video['height'],5),
                             round(q.z,5),round(min(q.visibility or 0,q.presence or 0),4)] for q in detection.pose_landmarks[0]]
                back.append({'t':target['t'],'landmarks':points})
    finally: cap.release()
    back.reverse();args.output.mkdir(parents=True,exist_ok=True)
    for name,frames in [('heavy-backward',back),('heavy-bidirectional',fuse_frames(fwd['frames'],back))]:
        r={k:deepcopy(v) for k,v in fwd.items() if k not in ['frames','metrics','elapsed_seconds','job_id']}
        r.update({'job_id':name,'inference_mode':name,'created':store.now(),'frames':frames,
                  'reverse_pass_seconds':round(time.monotonic()-started,3),
                  'metrics':measure(frames,video,fwd['clip'],fwd['hand']),
                  'notice':'Offline experimental 2D result; bidirectional XY only, forward Z retained. Not anatomical ground truth.'})
        (args.output/f'{name}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,r['metrics']['coverage'],r['metrics']['quality_summary'],flush=True)


if __name__=='__main__': main()
