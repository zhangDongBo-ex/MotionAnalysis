"""Registered full-clip upper-body RTMW image observations; never reads labels."""
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'data/research-python'))
import cv2
import numpy as np
from rtmlib import RTMPose
from scripts.run_joint_availability_v7_4 import OUT as PREVIOUS,SOURCE,read,write,digest,now,verify_inputs

OUT=ROOT/'data/qa/shoulder-image-evidence-v7-5'
RULES=dict(region='Confident finite MediaPipe points 0..24: head, arms and hips, excluding knees/feet.',
    external_padding_fraction=.15,model_internal_padding=1.25,input_size=[288,384],
    variants=['upper','upper-flipped'],no_temporal_input=True,labels_used=False,
    interpretation='Same pose model under changed crop and reflection; not independent models or calibrated visibility.')


def verify():
    data=verify_inputs()
    for name in ('receipt.json','export-receipt.json','final-receipt.json'):
        for p,h in read(PREVIOUS/name)['assets'].items():assert digest(PREVIOUS/p)==h,p
    for p,h in read(PREVIOUS/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    return data


def main():
    data=verify();OUT.mkdir(exist_ok=False);model=ROOT/'models/rtmw-x-384.onnx'
    files=[Path(__file__),model,SOURCE/'dataset.json']
    for s in data['clips']:files += [ROOT/s['path'],PREVIOUS/s['id']/'frames.json']
    inputs={str(p.relative_to(ROOT)):digest(p) for p in files}
    write(OUT/'manifest.json',dict(registered_utc=now(),rules=RULES,input_sha256=inputs))
    detector=RTMPose(str(model),model_input_size=(288,384),to_openpose=False,backend='onnxruntime',device='cpu')
    perm=list(range(133))
    for a,b in [(1,2),(3,4),(5,6),(7,8),(9,10),(11,12),(13,14),(15,16),(17,20),(18,21),(19,22)]+[(91+i,112+i) for i in range(21)]:perm[a],perm[b]=perm[b],perm[a]
    for s in data['clips']:
        started=time.monotonic();cid=s['id'];frames=read(PREVIOUS/cid/'frames.json')['frames'];cap=cv2.VideoCapture(str(ROOT/s['path']))
        outputs={v:[] for v in RULES['variants']}
        for i,f in enumerate(frames):
            ok,im=cap.read();assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-f['t'])<.0011
            h,w=im.shape[:2];p=np.asarray(f['landmarks'],float);box=None
            if p.shape==(33,4):
                xy=p[:25,:2]*[w,h];valid=(p[:25,3]>=.6)&np.isfinite(xy).all(axis=1)
                if valid.sum()>=8:
                    lo=xy[valid].min(axis=0);hi=xy[valid].max(axis=0);margin=(hi-lo)*RULES['external_padding_fraction']
                    lo=np.maximum(lo-margin,[0,0]);hi=np.minimum(hi+margin,[w,h])
                    if min(hi-lo)>=50:box=np.r_[lo,hi].tolist()
            for v in RULES['variants']:
                row=dict(t=f['t'],keypoints=None,scores=None,bbox=box)
                if box:
                    if v=='upper-flipped':
                        points,scores=detector(cv2.flip(im,1),bboxes=[[w-1-box[2],box[1],w-1-box[0],box[3]]])
                        points[:,:,0]=w-1-points[:,:,0];points=points[:,perm];scores=scores[:,perm]
                    else:points,scores=detector(im,bboxes=[box])
                    row.update(keypoints=points[0].tolist(),scores=scores[0].tolist())
                outputs[v].append(row)
            if (i+1)%60==0:print(cid,i+1,'/',len(frames),flush=True)
        assert not cap.read()[0];cap.release()
        for v,rows in outputs.items():write(OUT/cid/(v+'.json'),dict(frames=rows,variant=v,source_sha256=s['sha256'],model_sha256=inputs[str(model.relative_to(ROOT))],face_indices_valid=v!='upper-flipped'))
        print(cid,'seconds',round(time.monotonic()-started,2),flush=True)
    for p,h in inputs.items():assert digest(ROOT/p)==h,p
    write(OUT/'receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}))
    print('Completed full 372-frame image observations.',flush=True)


if __name__=='__main__':main()
