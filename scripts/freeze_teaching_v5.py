"""Create an immutable v5 snapshot before selecting a new teaching validation clip."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'data/qa/teaching-v5-holdout'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert not OUT.exists(), 'Never overwrite a frozen validation package.'
    previous = ROOT/'data/qa/teaching-heavy-stable-v5'
    plan = json.loads((previous/'plan.json').read_text(encoding='utf-8'))
    for group in ('protected_hashes', 'code_sha256'):
        for name, expected in plan[group].items():
            assert sha(ROOT/name) == expected, name
    code = [ROOT/'backend'/name for name in (
        'pose.py', 'metrics.py', 'quality.py', 'pose_stabilization.py',
        'pose_stabilization_v3.py', 'pose_stabilization_v4.py', 'pose_stabilization_v5.py')]
    protected = dict(plan['protected_hashes'])
    for p in [previous/'plan.json', previous/'evaluation.json', previous/'verification.json',
              previous/'report.html', previous/'A/result.json', previous/'B/result.json',
              ROOT/'models/pose_landmarker_heavy.task']:
        protected[str(p.relative_to(ROOT))] = sha(p)
    OUT.mkdir(parents=True)
    snapshot = OUT/'frozen-v5'
    for p in code+[previous/'plan.json', previous/'evaluation.json', previous/'A/result.json', previous/'B/result.json']:
        target = snapshot/p.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
    value = {'frozen_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
             'candidate': 'Frozen Heavy IMAGE + supported single-joint reversals v5',
             'parameters': {'mode': 'IMAGE', 'hand': 'right', 'roi': [0, 0, 1, 1],
                            'confidence_threshold': .6, 'sample_rate': 'native, capped at 60 Hz',
                            'preserve_source_invalid_angles': True,
                            'stabilization': plan['parameters']},
             'model_sha256': sha(ROOT/'models/pose_landmarker_heavy.task'),
             'code_sha256': {str(p.relative_to(ROOT)): sha(p) for p in code},
             'protected_hashes': protected,
             'snapshot_sha256': {str(p.relative_to(OUT)): sha(p) for p in snapshot.rglob('*') if p.is_file()},
             'protocol': 'Select a different unused source file by raw-video quality only; fix 15 uniform reference indices before inference. AI visual references precede inference; human review follows with model overlay and metrics hidden until final attestation. No parameter tuning on the new clip.',
             'production_promoted': False}
    (OUT/'freeze.json').write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Frozen v5:', value['frozen_at'], 'code files:', len(code), 'protected files:', len(protected))


if __name__ == '__main__':
    main()
