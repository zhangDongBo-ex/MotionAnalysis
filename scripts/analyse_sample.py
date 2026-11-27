"""Import a named real-video sample through the app API and save reproducible QA output."""
import argparse
import json
import time
from pathlib import Path

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--clip', nargs=3, type=float, metavar=('START', 'END', 'ANCHOR'), required=True)
    parser.add_argument('--roi', nargs=4, type=float, default=[0, 0, 1, 1])
    parser.add_argument('--view', choices=['side', 'rear', 'other'], default='rear')
    parser.add_argument('--hand', choices=['right', 'left'], default='right')
    parser.add_argument('--pose-model', choices=['full', 'heavy'])
    parser.add_argument('--notes', required=True, help='Include original source and any playback-speed limitations.')
    parser.add_argument('--session-id', help='Reanalyse an existing session instead of importing again.')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--base', default='http://127.0.0.1:8765')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.base, timeout=120) as client:
        if args.session_id:
            response = client.get(f'/api/sessions/{args.session_id}')
        else:
            with args.video.open('rb') as video:
                response = client.post('/api/sessions', files={'file': (args.name, video, 'video/mp4')})
        response.raise_for_status()
        session = response.json()
        edit = {'clip': dict(zip(('start', 'end', 'anchor'), args.clip)), 'hand': args.hand,
                'view': args.view, 'roi': args.roi, 'pose_model': args.pose_model or session.get('pose_model', 'full'),
                'reference_anchor': session['reference_anchor'], 'notes': args.notes}
        response = client.patch(f"/api/sessions/{session['id']}", json=edit)
        response.raise_for_status()
        session = response.json()
        started = time.monotonic()
        response = client.post(f"/api/sessions/{session['id']}/analyse")
        response.raise_for_status()
        job = response.json()
        print(f"session={session['id']} job={job['id']}", flush=True)
        while time.monotonic() - started < 180:
            response = client.get(f"/api/jobs/{job['id']}")
            response.raise_for_status()
            job = response.json()
            if job['status'] in ('completed', 'failed'):
                break
            time.sleep(.5)
        if job['status'] != 'completed':
            raise RuntimeError(job)
        elapsed = time.monotonic() - started
        response = client.get(f"/api/sessions/{session['id']}/result")
        response.raise_for_status()
        result = response.json()
        session['last_job'] = job['id']
        for name, data in [('session', session), ('result', result), ('job', job)]:
            (args.output / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
        points = [f['landmarks'] for f in result['frames']]
        joints = (12, 14, 16) if args.hand == 'right' else (11, 13, 15)
        summary = {'session_id': session['id'], 'job_id': job['id'], 'elapsed_seconds': round(elapsed, 2),
                   'video': session['video'], 'clip': result['clip'], 'roi': result['roi'],
                   'frames': len(points), 'detected_frames': sum(p is not None for p in points),
                   'joint_visible_frames': {name: sum(p is not None and p[index][3] >= .6 for p in points)
                                            for name, index in zip(('shoulder', 'elbow', 'wrist'), joints)},
                   'metrics': {k: v for k, v in result['metrics'].items() if k != 'series'}}
        (args.output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
