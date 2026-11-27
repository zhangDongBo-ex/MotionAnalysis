"""Contact sheets for raw-only selection, with no model inference."""
import argparse
from pathlib import Path
import cv2
from PIL import Image, ImageDraw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--start', type=float, default=0)
    p.add_argument('--end', type=float)
    p.add_argument('--step', type=float, default=10)
    p.add_argument('--crop', type=int, nargs=4)
    args = p.parse_args()
    cap = cv2.VideoCapture(str(args.source))
    fps, count = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    assert fps > 0 and count > 0 and args.step > 0
    end = min(args.end if args.end is not None else count / fps, count / fps)
    indices = range(round(args.start * fps), min(round(end * fps), count), max(1, round(args.step * fps)))
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        assert ok, i
        im = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if args.crop:
            im = im.crop(args.crop)
        im.thumbnail((384, 240))
        frames.append((i, im))
    cap.release()
    args.output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(frames), 18):
        items = frames[start:start+18]
        sheet = Image.new('RGB', (1152, ((len(items)+2)//3)*270), '#1c252b')
        draw = ImageDraw.Draw(sheet)
        for n, (i, im) in enumerate(items):
            x, y = n % 3 * 384, n // 3 * 270
            sheet.paste(im, (x+(384-im.width)//2, y+25))
            draw.text((x+8,y+5), f'#{i} / {i/fps:.3f}s', fill='white')
        target = args.output / f'contact-{start//18}.jpg'
        assert not target.exists(), 'Do not overwrite prior selection evidence'
        sheet.save(target, quality=93)
    print(f'{len(frames)} raw frames; {fps:.8f} fps; {count} total frames')


if __name__ == '__main__':
    main()
