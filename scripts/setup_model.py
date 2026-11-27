"""Download the pinned official model. No video is uploaded."""
import os
import argparse
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.store import MODELS

URL = 'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task'

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=['full', 'heavy'], default='full')
    variant = parser.parse_args().variant
    URL = f'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_{variant}/float16/1/pose_landmarker_{variant}.task'
    MODELS.mkdir(parents=True, exist_ok=True)
    destination = MODELS / f'pose_landmarker_{variant}.task'
    if destination.exists() and destination.stat().st_size > 1_000_000:
        print(f'Model ready: {destination}')
    else:
        temporary = destination.with_suffix('.download')
        try:
            print(f'Downloading official MediaPipe Pose Landmarker {variant.title()} v1...')
            with urllib.request.urlopen(URL, timeout=90) as response, temporary.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
            if temporary.stat().st_size < 1_000_000:
                raise RuntimeError('Incomplete model download')
            os.replace(temporary, destination)
            print(f'Model ready: {destination}')
        finally:
            temporary.unlink(missing_ok=True)
