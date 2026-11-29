"""Freeze a whole-clip Heavy diagnostic run as an additional validation comparison.

Keeps the original run and human annotations intact. The diagnostic input must be
an actual full-clip inference with the installed Heavy model; no per-frame mixing.
"""
import argparse
import copy
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import DIRECTORY, JOINTS, digest, load_assets
from backend.metrics import measure

OUTPUT = ROOT / 'data/qa/arm-validation-heavy-v1'


def export(source):
    if OUTPUT.exists():
        raise ValueError('A comparison already exists; refusing to overwrite it')
    _, _, seed, baseline, baseline_hash = load_assets()
    diagnostic = json.loads(source.read_text(encoding='utf-8'))
    model = ROOT / 'models/pose_landmarker_heavy.task'
    if (diagnostic['variant'] != 'heavy' or diagnostic['mode'] != 'VIDEO'
            or diagnostic['model_sha256'] != digest(model)
            or diagnostic['source_sha256'] != seed['source_sha256']):
        raise ValueError('Diagnostic source/model does not match the experiment')
    frames = copy.deepcopy(diagnostic['frames'])
    if len(frames) != len(baseline['frames']) or any(a['t'] != b['t'] for a, b in zip(frames, baseline['frames'])):
        raise ValueError('Comparison must align to every baseline frame')
    metrics = measure(frames, seed['video'], baseline['parameters']['clip'], seed['hand'])
    w, h = seed['video']['width'], seed['video']['height']
    for frame, metric in zip(frames, metrics['series']):
        points = {}
        for key, index in zip(JOINTS, (12, 14, 16)):
            p = frame['landmarks'][index] if frame['landmarks'] else None
            points[key] = {'xy': [p[0] * w, p[1] * h] if p else None,
                           'confidence': p[3] if p else None,
                           'usable': p is not None and p[3] >= .6 and 0 <= p[0] < 1 and 0 <= p[1] < 1}
        frame['joints'] = points
        frame['angle'] = metric['elbow'] if all(p['usable'] for p in points.values()) else None
    result = {
        'schema': 'motion-arm-heavy-comparison-v1', 'created_at': datetime.now(timezone.utc).isoformat(),
        'model': 'MediaPipe Pose Landmarker Heavy / float16 / v1', 'model_sha256': digest(model),
        'source_sha256': seed['source_sha256'], 'baseline_run_sha256': baseline_hash,
        'diagnostic_sha256': digest(source), 'export_code_sha256': digest(Path(__file__)),
        'parameters': baseline['parameters'], 'mode': 'VIDEO', 'frames': frames, 'metrics': metrics,
        'evaluation_scope': 'same reviewed clip; selected after examining Full failure; not an independent holdout',
        'measurement_approved': False, 'production_promoted': False,
    }
    OUTPUT.mkdir()
    (OUTPUT / 'diagnostic-input.json').write_bytes(source.read_bytes())
    (OUTPUT / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    receipt = {'assets': {p.name: digest(p) for p in sorted(OUTPUT.iterdir()) if p.is_file()}}
    (OUTPUT / 'receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
    print(f'Frozen {len(frames)} Heavy frames at {OUTPUT}; baseline {baseline_hash}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('diagnostic', type=Path)
    export(parser.parse_args().diagnostic)
