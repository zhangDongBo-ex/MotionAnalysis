"""Synchronized original / before / after upper-body detail at source CFR speed."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np
from render_pose_ablation import panel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('before',type=Path)
    parser.add_argument('after',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    before=json.loads(args.before.read_text(encoding='utf-8'))
    after=json.loads(args.after.read_text(encoding='utf-8'))
    assert [f['t'] for f in before['frames']]==[f['t'] for f in after['frames']]
    cap=cv2.VideoCapture(str(args.video));fps=cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps<=0: raise ValueError('Invalid video')
    crop=[600,260,1150,700]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent,prefix='localization-') as temp:
        temp_path=Path(temp)/'panels.mp4'
        writer=cv2.VideoWriter(str(temp_path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1320,400))
        if not writer.isOpened(): raise ValueError('Writer unavailable')
        count=0
        try:
            while True:
                ok,original=cap.read()
                if not ok: break
                t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
                if abs(t-count/fps)>.002: raise ValueError('CFR input required')
                cells=[panel(original,r,t,label,crop) for label,r in
                       [('Original | Upper-body detail',None),('Before | Full / full frame',before),('After | Heavy / person ROI',after)]]
                writer.write(np.hstack(cells));count+=1
        finally:
            cap.release();writer.release()
        subprocess.run(['ffmpeg','-y','-v','error','-i',str(temp_path),'-c:v','libx264','-crf','18',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)],check=True)
    print(f'{args.output}: {count} frames at {fps:g}fps')


if __name__=='__main__': main()
