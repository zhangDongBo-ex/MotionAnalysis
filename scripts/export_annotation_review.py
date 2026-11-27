"""Export original visual-reference marks alongside two untouched inference outputs."""
import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np
from render_pose_ablation import panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('video',type=Path);p.add_argument('annotations',type=Path)
    p.add_argument('before',type=Path);p.add_argument('candidate',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--candidate-label',default='Candidate | Heavy backward VIDEO')
    p.add_argument('--before-label',default='Before | Heavy forward VIDEO')
    p.add_argument('--extra-reference',type=Path,help='Additional non-overlapping frame references for preview only')
    p.add_argument('--snapshot-frames',type=int,nargs='+',default=[97,99,101])
    args=p.parse_args();a=json.loads(args.annotations.read_text(encoding='utf-8'))
    if hashlib.sha256(args.video.read_bytes()).hexdigest()!=a['source_sha256']:
        raise ValueError('Source bytes do not match visual references')
    before=json.loads(args.before.read_text(encoding='utf-8'));after=json.loads(args.candidate.read_text(encoding='utf-8'))
    if [f['t'] for f in before['frames']] != [f['t'] for f in after['frames']]:
        raise ValueError('Candidate sample alignment differs')
    refs={r['frame_index']:r for r in a['frames']};args.output.mkdir(parents=True,exist_ok=True)
    if args.extra_reference:
        extra=json.loads(args.extra_reference.read_text(encoding='utf-8'))
        if any(extra[k]!=a[k] for k in ('source_sha256','width','height','fps','hand')):
            raise ValueError('Extra reference source differs')
        if set(refs)&{r['frame_index'] for r in extra['frames']}:
            raise ValueError('Extra reference overwrites frozen frame')
        refs.update({r['frame_index']:r for r in extra['frames']})
    cap=cv2.VideoCapture(str(args.video));fps=cap.get(cv2.CAP_PROP_FPS);count=0
    with tempfile.TemporaryDirectory(dir=args.output,prefix='annotated-preview-') as temp:
        raw=Path(temp)/'raw.mp4';writer=cv2.VideoWriter(str(raw),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1320,348))
        if not writer.isOpened(): raise ValueError('Writer unavailable')
        try:
            while True:
                ok,original=cap.read()
                if not ok: break
                t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if abs(t-count/fps)>.0001: raise ValueError('Verified CFR source required')
                marked=original.copy();ref=refs.get(count)
                if ref:
                    for name,color in zip(a['joint_indices'],[(255,180,60),(60,230,255),(230,100,255)]):
                        if name not in ref:continue
                        xy=tuple(ref[name]['xy'])
                        cv2.circle(marked,xy,ref[name]['radius_px'],color,1,cv2.LINE_AA)
                        cv2.drawMarker(marked,xy,color,cv2.MARKER_CROSS,9,1)
                        cv2.putText(marked,name[0].upper(),(xy[0]+7,xy[1]-7),0,.45,color,1,cv2.LINE_AA)
                crop=[650,380,1120,700]
                cells=[panel(marked,None,t,'Visual estimate + uncertainty' if ref else 'Original | No reference on this frame',crop),
                       panel(original,before,t,args.before_label,crop),
                       panel(original,after,t,args.candidate_label,crop)]
                canvas=np.hstack(cells)
                writer.write(canvas)
                if count in args.snapshot_frames: cv2.imwrite(str(args.output/f'comparison-{count}.jpg'),canvas)
                count+=1
        finally: cap.release();writer.release()
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(raw),'-c:v','libx264','-crf','18','-pix_fmt','yuv420p',
                        '-movflags','+faststart',str(args.output/'annotated-before-candidate-60fps.mp4')],check=True)
    print(f'{count} frames at {fps:g}fps; candidate is NOT promoted to default.')


if __name__=='__main__':main()
