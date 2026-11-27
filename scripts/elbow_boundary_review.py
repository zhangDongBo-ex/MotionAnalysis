"""Build a model-blind boundary packet; evaluate only an attested human export."""
import argparse
import html
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.diagnose_side_elbow import verify_inputs, SOURCE
from scripts.run_independent_validation import read, write, digest
from scripts.evaluate_side_elbow_review import validate

OUT = ROOT / 'data/qa/elbow-boundary-review-v1'
V2 = ROOT / 'data/qa/elbow-candidate-v2'
GROUPS = {'boundary': [3, 4, 9, 10, 11, 19, 20, 75, 76],
          'previous_reversal': [25, 43, 45, 67]}
MODELS = {'baseline': SOURCE / 'results/side-arm/candidate.json',
          'v1': ROOT / 'data/qa/elbow-candidate-v1/side-arm/candidate.json',
          'v2': V2 / 'side-arm/candidate.json'}


def build():
    import cv2
    spec = verify_inputs()['clips'][0]
    run = read(V2 / 'run.json')
    assert run['status'] == 'COMPLETED_OFFLINE_ONLY'
    for path, sha in read(V2 / 'manifest.json')['input_sha256'].items():
        assert digest(ROOT / path) == sha
    assert digest(V2 / 'manifest.json') == run['manifest_sha256']
    receipt = read(V2 / 'preview/receipt.json')
    assert digest(V2 / 'run.json') == receipt['run_sha256']
    assert digest(V2 / 'verdict.json') == receipt['verdict_sha256']
    indices = sorted(sum(GROUPS.values(), []))
    assert not set(indices) & {18, 26} and len(indices) == len(set(indices)) == 13
    OUT.mkdir(exist_ok=False)
    manifest = dict(status='REGISTERED_BEFORE_NEW_HUMAN_LABELS', groups=GROUPS,
        source_sha256=spec['sha256'], source_selection_sha256=digest(SOURCE / 'selection.json'),
        model_sha256={k: digest(p) for k, p in MODELS.items()},
        v2_run_sha256=digest(V2 / 'run.json'), builder_sha256=digest(Path(__file__)),
        ui_sha256=digest(ROOT / 'scripts/elbow_boundary_review.html'),
        selection_reason='Known fusion transitions and four previous reversals; excludes two existing labels.',
        scope='Targeted development review of a reused slow demonstration; not an independent holdout.',
        existing_labels_not_repeated=[18, 26], production_promotion=False)
    write(OUT / 'manifest.json', manifest)
    packet = dict(schema='motion-analysis-single-elbow-human-v1',
        packet_id='side-elbow-boundary-v1-13-new-frames', status='PENDING_HUMAN_REVIEW',
        human_attestation=False, reviewer=None, joint_id=14,
        joint_name='运动员右肘（抬起持拍臂）',
        source_url='https://www.bilibili.com/video/BV1ST411g7sR/',
        source_sha256=spec['sha256'], selection_manifest_sha256=digest(OUT / 'manifest.json'), frames=[])
    cap = cv2.VideoCapture(str(ROOT / spec['path']))
    try:
        for i, t in enumerate(spec['times']):
            ok, frame = cap.read()
            assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - t) < .0011
            if i not in indices:
                continue
            height, width = frame.shape[:2]
            name = f'raw-{i:03}.png'
            assert cv2.imwrite(str(OUT / name), frame)
            packet['frames'].append(dict(index=i, source_t=spec['source_times'][i],
                image=name, image_sha256=digest(OUT / name), width=width, height=height,
                status='unreviewed', xy=None))
        assert not cap.read()[0]
    finally:
        cap.release()
    assert [f['index'] for f in packet['frames']] == indices
    write(OUT / 'labels-template.json', packet)
    page = (ROOT / 'scripts/elbow_boundary_review.html').read_text(encoding='utf-8')
    page = page.replace('__PACKET_DATA__', json.dumps(packet, ensure_ascii=False))
    (OUT / 'index.html').write_text(page, encoding='utf-8')
    write(OUT / 'receipt.json', dict(assets={p.name: digest(p) for p in OUT.iterdir() if p.is_file()}))
    verify_packet()
    print(OUT / 'index.html')


def verify_packet():
    spec = verify_inputs()['clips'][0]
    for name, sha in read(OUT / 'receipt.json')['assets'].items():
        if digest(OUT / name) != sha:
            raise ValueError(f'Packet artifact changed: {name}')
    template, manifest = read(OUT / 'labels-template.json'), read(OUT / 'manifest.json')
    assert template['selection_manifest_sha256'] == digest(OUT / 'manifest.json')
    assert template['source_sha256'] == spec['sha256'] == manifest['source_sha256']
    assert manifest['source_selection_sha256'] == digest(SOURCE / 'selection.json')
    assert manifest['v2_run_sha256'] == digest(V2 / 'run.json')
    for name, path in MODELS.items():
        assert digest(path) == manifest['model_sha256'][name]
    for row in template['frames']:
        assert digest(OUT / row['image']) == row['image_sha256']
        assert row['source_t'] == spec['source_times'][row['index']]
    return template, spec


def compare(labels, models):
    """Compute same-frame paired distances; unknown references never contribute."""
    rows = []
    for ref in labels['frames']:
        row = dict(index=ref['index'], source_t=ref['source_t'], status=ref['status'],
                   human_xy=ref['xy'], group=next(k for k, v in GROUPS.items() if ref['index'] in v),
                   distance_px={})
        for name, frames in models.items():
            landmarks = frames[ref['index']]['landmarks']
            xy = [landmarks[14][0] * ref['width'], landmarks[14][1] * ref['height']] if landmarks else None
            row['distance_px'][name] = math.dist(xy, ref['xy']) if xy and ref['status'] == 'visible' else None
        rows.append(row)
    summary = {}
    for group in ['all', *GROUPS]:
        subset = [r for r in rows if group == 'all' or r['group'] == group]
        paired = [r for r in subset if all(d is not None for d in r['distance_px'].values())]
        summary[group] = dict(total=len(subset), visible=sum(r['status'] == 'visible' for r in subset),
            paired_count=len(paired),
            mean_distance_px={k: sum(r['distance_px'][k] for r in paired) / len(paired) if paired else None for k in models},
            v2_minus_baseline_px=[dict(index=r['index'], delta=r['distance_px']['v2']-r['distance_px']['baseline']) for r in paired],
            v2_minus_v1_px=[dict(index=r['index'], delta=r['distance_px']['v2']-r['distance_px']['v1']) for r in paired])
    return dict(status='TARGETED_HUMAN_REFERENCE_COMPARISON_NOT_HOLDOUT', frames=rows, summary=summary,
                production_promoted=False, threshold_changed=False,
                reference_scope='Single reviewer 2D clicks, no uncertainty radius; prior two points not pooled.',
                interpretation='Negative paired delta means closer to this human reference, not proven anatomical accuracy.')


def evaluate(path):
    template, spec = verify_packet()
    labels = read(path)
    validate(labels, template)
    models = {k: read(p)['frames'] for k, p in MODELS.items()}
    for ref in template['frames']:
        assert all(f[ref['index']]['t'] == spec['times'][ref['index']] for f in models.values())
    report = compare(labels, models)
    sha = digest(path)
    report.update(human_review_sha256=sha, reviewer=labels['reviewer'],
                  packet_manifest_sha256=digest(OUT / 'manifest.json'),
                  model_sha256=read(OUT / 'manifest.json')['model_sha256'])
    target = OUT / f'evaluation-{sha[:12]}'
    target.mkdir(exist_ok=False)
    shutil.copy2(path, target / 'human-review.json')
    assert digest(target / 'human-review.json') == sha
    write(target / 'evaluation.json', report)
    fmt = lambda v: '不可比较' if v is None else f'{v:.2f}'
    table = '<table><tr><th>原视频秒数</th><th>状态</th><th>原结果 / px</th><th>V1 / px</th><th>V2 / px</th></tr>'
    for row in report['frames']:
        table += f'<tr><td>{row["source_t"]:.3f}</td><td>{html.escape(row["status"])}</td>'
        table += ''.join(f'<td>{fmt(row["distance_px"][k])}</td>' for k in MODELS) + '</tr>'
    table += '</table>'
    summaries = ''.join(f'<p>{html.escape(group)}：可成对比较 {s["paired_count"]} 帧；原结果 / V1 / V2 平均偏差：' +
                        ' / '.join(fmt(s['mean_distance_px'][k]) for k in MODELS) + ' px。</p>' for group, s in report['summary'].items())
    page = '<!doctype html><meta charset="utf-8"><title>边界人工复核对比</title><style>body{max-width:960px;margin:30px auto;font:16px/1.8 system-ui}td,th{border:1px solid #bbb;padding:8px}table{border-collapse:collapse}</style><h1>边界人工复核对比</h1><p>这是已知问题位置的定向复核，不能代表独立样本准确率。保留所有不确定和遮挡记录；仅在三版都有点位且人工可见时计算成对均值。原来的两个人工点不混入此次均值，工作台和阈值未改变。</p>' + summaries + table + '<p><a href="evaluation.json">逐点数据与差值</a> · <a href="human-review.json">原始人工标注</a></p>'
    (target / 'index.html').write_text(page, encoding='utf-8')
    write(target / 'receipt.json', dict(evaluator_sha256=digest(Path(__file__)), assets={p.name: digest(p) for p in target.iterdir() if p.is_file()}))
    verify_packet()
    print(target / 'index.html')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['build', 'evaluate', 'verify'])
    parser.add_argument('labels', type=Path, nargs='?')
    args = parser.parse_args()
    if args.command == 'build': build()
    elif args.command == 'verify': verify_packet(); print('Packet and model hashes verified')
    else:
        if args.labels is None: parser.error('evaluate requires the human export path')
        evaluate(args.labels)
