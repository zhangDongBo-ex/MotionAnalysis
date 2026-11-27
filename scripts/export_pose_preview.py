"""Export original/pose side-by-side video for visual QA, preserving source playback speed."""
import argparse
import bisect
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from inspect_pose import draw_pose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--source-start', type=float, default=0, help='Offset of the clip in its original source, in seconds.')
    parser.add_argument('--source-label', default='Original video')
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8'))
    times = [frame['t'] for frame in result['frames']]
    cap = cv2.VideoCapture(str(args.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError('Cannot open input video')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # This QA export uses nominal fps; only use with the verified CFR sample.
    with tempfile.TemporaryDirectory(prefix='pose-preview-', dir=args.output.parent) as temp:
        intermediate = Path(temp) / 'preview.mp4'
        writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*'mp4v'), fps, (1280, 412))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError('Cannot create video writer')
        count = 0
        try:
            while True:
                ok, original = cap.read()
                if not ok:
                    break
                timestamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if abs(timestamp - count / fps) > .002:
                    raise ValueError('QA exporter requires CFR input; source timestamps differ from nominal fps')
                count += 1
                overlay = original.copy()
                i = min(bisect.bisect_left(times, timestamp), len(times) - 1)
                candidates = result['frames'][max(0, i - 1):i + 1]
                frame = min(candidates, key=lambda f: abs(f['t'] - timestamp))
                if abs(frame['t'] - timestamp) <= .1:
                    draw_pose(overlay, frame, result['hand'])
                canvas = np.zeros((412, 1280, 3), dtype=np.uint8)
                # Preserve source aspect ratio, including wider-than-16:9 public samples.
                h, w = original.shape[:2]
                scale = min(640 / w, 360 / h)
                dw, dh = round(w * scale), round(h * scale)
                x, y = (640 - dw) // 2, 32 + (360 - dh) // 2
                canvas[y:y + dh, x:x + dw] = cv2.resize(original, (dw, dh), interpolation=cv2.INTER_AREA)
                canvas[y:y + dh, 640 + x:640 + x + dw] = cv2.resize(overlay, (dw, dh), interpolation=cv2.INTER_AREA)
                cv2.putText(canvas, args.source_label, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, .6, (235, 235, 235), 1, cv2.LINE_AA)
                excluded = frame.get('quality', {}).get('excluded', False)
                title = 'EXCLUDED | Shape / joint jump | Raw pose retained' if excluded else 'MediaPipe Full | Joints with score >=0.6'
                cv2.putText(canvas, title, (650, 23), cv2.FONT_HERSHEY_SIMPLEX, .55,
                            (110, 170, 255) if excluded else (235, 235, 235), 1, cv2.LINE_AA)
                cv2.putText(canvas, f'Clip {timestamp:.2f}s | Source {args.source_start + timestamp:.2f}s | {fps:g} fps | Not a technique score', (10, 407), cv2.FONT_HERSHEY_SIMPLEX, .45, (210, 210, 210), 1, cv2.LINE_AA)
                writer.write(canvas)
        finally:
            writer.release()
            cap.release()
        subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', str(intermediate), '-c:v', 'libx264',
                        '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(args.output)], check=True)
    print(f'{args.output.resolve()} ({count} frames)')


if __name__ == '__main__':
    main()
