"""Render identical source frames, crops and joint colors for manual comparison."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def draw_arm(image, frame, hand):
    if not frame['landmarks']:
        return
    ids = (12, 14, 16) if hand == 'right' else (11, 13, 15)
    h, w = image.shape[:2]
    points = frame['landmarks']
    xy = {i: (round(points[i][0] * w), round(points[i][1] * h)) for i in ids}
    for a, b in zip(ids, ids[1:]):
        if min(points[a][3], points[b][3]) >= .6:
            estimate=frame.get('wrist_bridge',{}).get('estimated') and b==frame['wrist_bridge']['joint']
            cv2.line(image, xy[a], xy[b], (40,160,255) if estimate else (240,230,120), 2, cv2.LINE_AA)
    for i, color, name in zip(ids, [(255, 180, 60), (60, 230, 255), (230, 100, 255)], ['S', 'E', 'W']):
        if points[i][3] >= .6:
            if frame.get('wrist_bridge',{}).get('estimated') and i==frame['wrist_bridge']['joint']:
                color=(40,160,255);name='W~'
            cv2.circle(image, xy[i], 5, color, 2, cv2.LINE_AA)
            cv2.putText(image, name, (xy[i][0]+7, xy[i][1]-5), cv2.FONT_HERSHEY_SIMPLEX, .4, color, 1, cv2.LINE_AA)


def panel(original, result, t, title, crop, width=440):
    image = original.copy()
    frame = min(result['frames'], key=lambda f: abs(f['t'] - t)) if result else None
    if frame:
        if abs(frame['t'] - t) > .001:
            raise ValueError('Comparison requires exact sample alignment')
        draw_arm(image, frame, result['hand'])
    x0,y0,x1,y1 = crop
    image = image[y0:y1,x0:x1]
    height = round(image.shape[0] * width / image.shape[1])
    canvas = np.zeros((height+48,width,3),dtype=np.uint8)
    canvas[48:] = cv2.resize(image,(width,height),interpolation=cv2.INTER_AREA)
    cv2.putText(canvas,title,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
    angle = next((s['elbow'] for s in result['metrics']['series'] if abs(s['t']-t)<.00001),None) if result else None
    label = f'{t:.5f}s' + (f' | elbow {angle}' if result else ' | original pixels')
    if frame and frame.get('wrist_bridge',{}).get('estimated'):
        label=f'{t:.5f}s | ESTIMATED wrist; metrics excluded'
    if frame and frame.get('wrist_observation',{}).get('applied'):
        label=f'{t:.5f}s | IMAGE wrist; metrics excluded'
    cv2.putText(canvas,label,(8,39),cv2.FONT_HERSHEY_SIMPLEX,.42,(180,190,205),1,cv2.LINE_AA)
    return canvas


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--result',nargs=2,action='append',metavar=('LABEL','JSON'),required=True)
    parser.add_argument('--times',type=float,nargs='+',required=True)
    parser.add_argument('--crop',type=int,nargs=4,default=[600,260,1150,700])
    args=parser.parse_args()
    variants=[('Original',None)]+[(name,json.loads(Path(p).read_text(encoding='utf-8'))) for name,p in args.result]
    cap=cv2.VideoCapture(str(args.video)); rows=[]
    for t in args.times:
        cap.set(cv2.CAP_PROP_POS_MSEC,t*1000);ok,original=cap.read()
        if not ok: raise ValueError('Frame missing')
        actual=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
        rows.append(np.hstack([panel(original,r,actual,name,args.crop) for name,r in variants]))
    cap.release()
    if not cv2.imwrite(str(args.output),np.vstack(rows)): raise IOError(args.output)
    print(args.output)


if __name__=='__main__': main()
