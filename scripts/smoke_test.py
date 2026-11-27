"""Integration check against a running local service, with an explicitly supplied fixture."""
import argparse
import json
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('video', type=Path)
    parser.add_argument('--base', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    with httpx.Client(base_url=args.base, timeout=120) as client:
        with args.video.open('rb') as video:
            response = client.post('/api/sessions', files={'file': ('姿态管线测试（非羽毛球）.mp4', video, 'video/mp4')})
        response.raise_for_status()
        session = response.json()
        with args.video.open('rb') as video:
            response = client.post(f"/api/sessions/{session['id']}/reference", files={'file': ('对照管线测试.mp4', video, 'video/mp4')})
        response.raise_for_status()
        response = client.post(f"/api/sessions/{session['id']}/analyse")
        response.raise_for_status()
        job = response.json()
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = client.get(f"/api/jobs/{job['id']}")
            response.raise_for_status()
            job = response.json()
            if job['status'] in ('completed', 'failed'):
                break
            time.sleep(.5)
        if job['status'] != 'completed':
            raise RuntimeError(job)
        response = client.get(f"/api/sessions/{session['id']}/result")
        response.raise_for_status()
        result = response.json()
        assert result['frame_count'] > 10
        assert all(a['t'] < b['t'] for a, b in zip(result['frames'], result['frames'][1:]))
        print(json.dumps({'session_id': session['id'], 'frames': result['frame_count'], 'detected_frames': sum(f['landmarks'] is not None for f in result['frames']), 'coverage': result['metrics']['coverage'], 'anchor_elbow': result['metrics']['anchor_elbow'], 'warnings': result['metrics']['warnings']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
