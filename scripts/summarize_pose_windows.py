"""Summarize manually chosen pose-review windows without treating confidence as accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np


def summarize(result, start, end):
    frames = [f for f in result['frames'] if start - 1e-5 <= f['t'] <= end + 1e-5]
    indices = (11, 13, 15) if result['hand'] == 'left' else (12, 14, 16)
    intervals = np.diff([f['t'] for f in result['frames']])
    step = float(np.median(intervals)) if len(intervals) else 0
    missing, run, groups = [], [], []
    scores = {name: [] for name in ('shoulder', 'elbow', 'wrist')}
    measurements = {s['t']: s for s in result['metrics']['series']}
    for frame in frames:
        points = frame['landmarks']
        good = measurements.get(frame['t'], {}).get('elbow') is not None
        for name, index in zip(scores, indices):
            if points:
                scores[name].append(points[index][3])
        if not good:
            missing.append(frame['t'])
            run.append(frame['t'])
        elif run:
            groups.append(run)
            run = []
    if run:
        groups.append(run)
    series = [s for s in result['metrics']['series'] if start - 1e-5 <= s['t'] <= end + 1e-5]
    return {
        'start': start, 'end': end, 'frames': len(frames),
        'valid_frames': len(frames) - len(missing),
        'excluded_frames': sum(f.get('quality', {}).get('excluded', False) for f in frames),
        'coverage': round((len(frames) - len(missing)) / len(frames), 4) if frames else None,
        'missing_runs': [{'start': g[0], 'end': g[-1], 'frames': len(g),
                          'support_seconds': round(g[-1] - g[0] + step, 4)} for g in groups],
        'joint_confidence': {name: {'min': min(values), 'median': round(float(np.median(values)), 4),
                                    'passing': sum(v >= .6 for v in values)} if values else None
                             for name, values in scores.items()},
        'elbow_series': [{'t': s['t'], 'angle': s['elbow']} for s in series],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('result', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--window', action='append', nargs=3, metavar=('NAME', 'START', 'END'), required=True)
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8'))
    report = {'job_id': result['job_id'], 'hand': result['hand'], 'threshold': .6,
              'note': 'Manually selected observation windows, not automatic event detection or accuracy scores.',
              'windows': {name: summarize(result, float(start), float(end)) for name, start, end in args.window}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(args.output.resolve())
    for name, window in report['windows'].items():
        print(f"{name}: {window['valid_frames']}/{window['frames']} valid; coverage={window['coverage']}")


if __name__ == '__main__':
    main()
