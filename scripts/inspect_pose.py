"""Create timestamped contact sheets for manual pose QA (not an accuracy score)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23),
               (12, 24), (23, 24), (23, 25), (25, 27), (24, 26), (26, 28),
               (27, 29), (29, 31), (28, 30), (30, 32)]


def draw_pose(image, frame, hand):
    points = frame.get('landmarks')
    if not points:
        return
    h, w = image.shape[:2]
    xy = lambda i: (round(points[i][0] * w), round(points[i][1] * h))
    for a, b in CONNECTIONS:
        if min(points[a][3], points[b][3]) < .6:
            continue
        color = (89, 189, 243) if a in ((11, 13) if hand == 'left' else (12, 14)) else (238, 201, 89)
        cv2.line(image, xy(a), xy(b), color, 3, cv2.LINE_AA)
    for i in range(11, 33):
        if points[i][3] >= .6:
            cv2.circle(image, xy(i), 4, (255, 255, 255), -1, cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--times', nargs='+', type=float, required=True)
    parser.add_argument('--result', type=Path)
    parser.add_argument('--columns', type=int, default=4)
    parser.add_argument('--width', type=int, default=480)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8')) if args.result else None
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open {args.video}')
    cells = []
    try:
        for target in args.times:
            cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
            ok, image = cap.read()
            if not ok:
                raise RuntimeError(f'No frame at {target}s')
            timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            label = f't={timestamp:.3f}s'
            if result:
                nearest = min(result['frames'], key=lambda f: abs(f['t'] - timestamp))
                if abs(nearest['t'] - timestamp) <= .1:
                    draw_pose(image, nearest, result['hand'])
                    series = min(result['metrics']['series'], key=lambda f: abs(f['t'] - timestamp))
                    label += f"  elbow={series['elbow']} deg"
                    if nearest.get('quality', {}).get('excluded'):
                        label += ' EXCLUDED'
            height = round(image.shape[0] * args.width / image.shape[1])
            cell = np.zeros((height + 30, args.width, 3), dtype=np.uint8)
            cell[:height] = cv2.resize(image, (args.width, height), interpolation=cv2.INTER_AREA)
            cv2.putText(cell, label, (10, height + 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (240, 240, 240), 1, cv2.LINE_AA)
            cells.append(cell)
    finally:
        cap.release()
    while len(cells) % args.columns:
        cells.append(np.zeros_like(cells[0]))
    sheet = np.vstack([np.hstack(cells[i:i + args.columns]) for i in range(0, len(cells), args.columns)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), sheet):
        raise RuntimeError('Could not save contact sheet')
    print(args.output.resolve())


if __name__ == '__main__':
    main()
