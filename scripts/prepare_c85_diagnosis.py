"""Preserve the frozen C trial and prepare a separate post-hoc reference review."""
from copy import deepcopy
from datetime import datetime
import hashlib
import html
import itertools
import json
import math
from pathlib import Path
import shutil
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.arm_validation import JOINTS, build_summary, load_state, validate_frames
from scripts.prepare_teaching_v5_holdout import check_freeze, read, sha, write

QA = ROOT/'data/qa'
OUT = QA/'teaching-c85-diagnosis'
PARENT = 'teaching-v5-holdout-v1'
DATASET = 'teaching-c85-review-v1'
SOURCE = QA/f'arm-validation-{PARENT}'
SOURCE_V5 = QA/f'arm-validation-{PARENT}-comparison'
TARGET = QA/f'arm-validation-{DATASET}'
COMPARISON = QA/f'arm-validation-{DATASET}-comparison'
EXPECTED_REVISION = '31e2bc9ee7ddb497fdf92c9a8d8e6572ccb0a65fed21166b239eede877fce06e'


def angle(points):
    # Independent atan2 implementation, not the application's acos routine.
    a, b, c = points
    u, v = [a[k]-b[k] for k in (0, 1)], [c[k]-b[k] for k in (0, 1)]
    assert math.hypot(*u)*math.hypot(*v) > 1e-6
    return math.degrees(math.atan2(abs(u[0]*v[1]-u[1]*v[0]), sum(x*y for x, y in zip(u, v))))


def xy(frame):
    return [frame['joints'][j]['xy'] for j in JOINTS]


def main():
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    assert not TARGET.exists() and not COMPARISON.exists() and not (OUT/'diagnosis.json').exists(), 'Preserve existing diagnosis/review.'
    OUT.mkdir(exist_ok=True)
    frozen = check_freeze()
    state = load_state(PARENT)
    assert state['revision'] == EXPECTED_REVISION and state['kind'] == 'human'
    assert state['human_attestation'] and state['summary']['confirmed'] == 15
    old_review = read(SOURCE/'review.json')
    seed_original = read(SOURCE/'ai-reference.json')
    old = next(f for f in old_review['frames'] if f['index'] == 85)
    original_frame = next(f for f in seed_original['frames'] if f['index'] == 85)
    assert old['joints']['elbow']['xy'] == [814.8, 651.3]
    raw, stable = read(SOURCE/'result.json'), read(SOURCE_V5/'result.json')
    assert raw['frames'][85]['landmarks'] == stable['frames'][85]['landmarks']
    assert raw['frames'][85]['angle'] == stable['frames'][85]['angle'] == 71.5
    assert stable['frames'][85]['stabilization']['reason'] == 'motion_gate'

    protected = {**frozen['protected_hashes'], **frozen['code_sha256']}
    for folder in (SOURCE, SOURCE_V5):
        protected.update({str(p.relative_to(ROOT)): sha(p) for p in folder.iterdir() if p.is_file()})
    protected[str((QA/'teaching-v5-holdout/freeze.json').relative_to(ROOT))] = sha(QA/'teaching-v5-holdout/freeze.json')
    created = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    write(OUT/'plan.json', {'created_at': created, 'parent_dataset': PARENT,
        'parent_revision': state['revision'], 'parent_review_sha256': sha(SOURCE/'review.json'),
        'protected_hashes': protected, 'script_sha256': sha(Path(__file__)),
        'policy': 'No new inference, no smoothing change, no replacement of the original review. Separate post-model AI proposal requiring user confirmation.',
        'prior_model_exposure': True, 'human_attestation': False})
    for src, name in [(SOURCE/'review.json', 'review-before.json'), (SOURCE/'result.json', 'raw-heavy-before.json'),
                      (SOURCE_V5/'result.json', 'frozen-v5-before.json')]:
        shutil.copy2(src, OUT/name)
    write(OUT/'state-before.json', state)

    # Verify the exact displayed native frame and all stored angle calculations.
    cap = cv2.VideoCapture(str(SOURCE/'video.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 85)
    ok, bgr = cap.read()
    stamp = cap.get(cv2.CAP_PROP_POS_MSEC)/1000
    cap.release()
    image = Image.open(SOURCE/'frame-085.png').convert('RGB')
    assert ok and image.tobytes() == cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).tobytes()
    assert abs(stamp-original_frame['t']) < .001 and abs(stamp-raw['frames'][85]['t']) < .001
    for run in (raw, stable):
        for f in run['frames']:
            if f['angle'] is not None:
                assert round(angle(xy(f)), 1) == f['angle']

    proposal = deepcopy(old)
    # Raw contour estimates from frames 79/81/83/84/85/86/87/89/91. The model
    # has already been seen; these are not independent anatomical ground truth.
    # Keep the previously reviewed shoulder; revise the elbow region and cuff.
    proposal['joints']['elbow'] = {'status': 'visible', 'xy': [812.0, 676.0], 'uncertainty_px': 20.0}
    proposal['joints']['wrist'] = {'status': 'visible', 'xy': [834.0, 668.0], 'uncertainty_px': 12.0}
    proposal['confirmed'] = False
    proposal['note'] = ('#85 事后诊断 AI 建议，待本人确认：肘从 (814.8,651.3) 暂移至袖内肘区 (812,676)，'
        '腕从 (836.3,684.2) 暂移至手与袖口交界中心 (834,668)；肩沿用原复核点。'
        '长袖、模糊和前臂投影缩短使肘中心不确定，看不清请标“不确定”。已看过算法结果，非独立验证；'
        '原 C 段 15 帧记录与冻结 v5 均保留，本入口仅保存单独修正复核。')
    write(OUT/'visual-proposal.json', {'created_at': created, 'kind': 'ai', 'human_attestation': False,
        'prior_model_exposure': True, 'basis': 'Native frame 85 and adjacent raw-image contours; no model rerun or error-minimizing coordinate search.',
        'frames': [proposal]})

    reference_angle, proposal_angle = angle(xy(old)), angle(xy(proposal))
    prediction = raw['frames'][85]
    contributions = dict.fromkeys(JOINTS, 0.)
    for order in itertools.permutations(range(3)):
        points = deepcopy(xy(old))
        for k in order:
            before = angle(points)
            points[k] = xy(prediction)[k]
            contributions[JOINTS[k]] += (angle(points)-before)/6
    assert math.isclose(sum(contributions.values()), angle(xy(prediction))-reference_angle, abs_tol=1e-8)
    sensitivity = []
    for dx, dy in ((-4, 0), (4, 0), (0, -4), (0, 4)):
        points = deepcopy(xy(proposal)); points[1] = [points[1][0]+dx, points[1][1]+dy]
        sensitivity.append({'elbow_offset_px': [dx, dy], 'reference_angle': angle(points),
                            'model_error': abs(prediction['angle']-angle(points))})
    diagnosis = {'created_at': created, 'parent_revision': state['revision'], 'frame': 85,
        'source_t': original_frame['source_t'], 'native_frame_matches_video': True,
        'timestamp_matches': True, 'independent_angle_formula_verified_frames': 120,
        'raw_and_v5_frame_85_identical': True, 'v5_gate': stable['frames'][85]['stabilization'],
        'original_frame': old, 'proposal': proposal, 'original_reference_angle': reference_angle,
        'proposed_reference_angle': proposal_angle, 'model_angle': prediction['angle'],
        'original_absolute_error': abs(prediction['angle']-reference_angle),
        'provisional_absolute_error': abs(prediction['angle']-proposal_angle),
        'original_distance_px': {j: math.dist(old['joints'][j]['xy'], prediction['joints'][j]['xy']) for j in JOINTS},
        'provisional_distance_px': {j: math.dist(proposal['joints'][j]['xy'], prediction['joints'][j]['xy']) for j in JOINTS},
        'signed_geometric_contributions_deg': contributions,
        'attribution_limit': 'Average coordinate-substitution contribution over all 6 orders; geometry only, not anatomical causality.',
        'proposal_elbow_sensitivity': sensitivity, 'sensitivity_is_not_confidence_interval': True,
        'projected_forearm_length_px': {'original_reference': math.dist(*xy(old)[1:]),
                                      'proposal': math.dist(*xy(proposal)[1:]), 'model': math.dist(*xy(prediction)[1:])},
        'neighbors': [{'index': i, 'angle': raw['frames'][i]['angle'], 'joints': raw['frames'][i]['joints']} for i in range(79, 92)],
        'finding': 'Reference elbow lies near an upper sleeve crease and wrist near the lower palm/cuff contour. The raw images suggest revising these points, but the clothed elbow center is uncertain. No frame mismatch, angle formula bug or v5-induced change was found. Residual model/visual-reference disagreement remains.',
        'human_confirmation_required': True, 'prior_model_exposure': True,
        'production_promoted': False, 'original_human_review_modified': False}
    write(OUT/'diagnosis.json', diagnosis)

    # An independent review package: byte-identical source media and frame
    # outputs, new metadata binding them to the single pending AI reference.
    TARGET.mkdir(); COMPARISON.mkdir()
    seed = deepcopy(seed_original)
    seed.update(dataset_id=DATASET, created_at=created, kind='ai', human_attestation=False,
        prior_model_exposure=True, parent_dataset_id=PARENT, parent_revision=state['revision'],
        parent_review_sha256=sha(SOURCE/'review.json'), review_protocol='posthoc_reference_audit',
        reference_method='Post-model visual correction proposal; separate from the original holdout review',
        crop=[750, 500, 960, 730], frames=[{**original_frame, **proposal}])
    seed.pop('ai_reference_completed_at', None)
    seed['selection'] = {'method': 'Post-hoc audit of the largest original C angle disagreement', 'sample_indices': [85],
        'description': 'C 段 #85 单独修正复核：AI 建议下移肘点、上移腕点，肩沿用原人工点。请结合原图核对；看不清可标不确定。原 C 段 15/15 复核和冻结 v5 输出完整保留，本次保存不会覆盖原记录。',
        'evaluation_scope': '查看误差后的参考修正，非独立测试。Heavy 与 v5 复用原始冻结输出；误差变化来自参考变化，不是算法改善。'}
    validate_frames(seed['frames'], seed)
    write(TARGET/'ai-reference.json', seed)
    for name in ('video.mp4', 'frame-085.png'):
        shutil.copy2(SOURCE/name, TARGET/name)
    write(TARGET/'freeze.json', {'created_at': created, 'plan_sha256': sha(OUT/'plan.json'),
        'parent_dataset_id': PARENT, 'parent_revision': state['revision'], 'parent_review_sha256': sha(SOURCE/'review.json'),
        'original_raw_run_sha256': sha(SOURCE/'result.json'), 'original_v5_run_sha256': sha(SOURCE_V5/'result.json'),
        'frozen_v5_manifest_sha256': sha(QA/'teaching-v5-holdout/freeze.json'), 'prior_model_exposure': True})
    baseline = deepcopy(raw)
    baseline.update(dataset_id=DATASET, ai_reference_sha256=sha(TARGET/'ai-reference.json'),
                    original_run_sha256=sha(SOURCE/'result.json'))
    write(TARGET/'result.json', baseline)
    comparison = deepcopy(stable)
    comparison.update(dataset_id=DATASET, baseline_run_sha256=sha(TARGET/'result.json'),
        ai_reference_sha256=sha(TARGET/'ai-reference.json'), original_run_sha256=sha(SOURCE_V5/'result.json'),
        evaluation_scope=seed['selection']['evaluation_scope'])
    write(COMPARISON/'result.json', comparison)
    write(COMPARISON/'diagnostic-input.json', {'parent_dataset_id': PARENT,
        'original_raw_run_sha256': sha(SOURCE/'result.json'), 'original_v5_run_sha256': sha(SOURCE_V5/'result.json'),
        'frames_reused_without_modification': True, 'diagnosis_sha256': sha(OUT/'diagnosis.json')})
    for folder in (TARGET, COMPARISON):
        write(folder/'receipt.json', {'assets': {p.name: sha(p) for p in folder.iterdir() if p.is_file()}})
    new_state = load_state(DATASET)
    assert new_state['kind'] == 'ai' and new_state['summary']['confirmed'] == 0 and new_state['summary']['sample_count'] == 1
    assert not new_state['human_attestation'] and new_state['summary']['provisional']
    assert new_state['review_protocol'] == 'posthoc_reference_audit'
    assert baseline['frames'] == raw['frames'] and comparison['frames'] == stable['frames']
    assert math.isclose(new_state['summary']['comparisons'][0]['angle_error'], diagnosis['provisional_absolute_error'], abs_tol=1e-9)
    assert load_state(PARENT) == state
    write(OUT/'state-ai.json', new_state)

    # Scientific overlay of measured coordinates; image pixels are not synthesized.
    crop, scale = (760, 520, 930, 725), 3
    chart = Image.new('RGB', (1020, 1330), '#14212d'); draw = ImageDraw.Draw(chart)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 19)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 15)
    panels = [('Raw image (no points)', None, None), ('Saved human reference', old, reference_angle),
              ('AI proposal - NOT CONFIRMED', proposal, proposal_angle), ('Heavy = frozen v5 (unchanged)', prediction, prediction['angle'])]
    for n, (label, frame, value) in enumerate(panels):
        x, y = n%2*510, n//2*665
        chart.paste(image.crop(crop).resize((510, 615)), (x, y+50))
        draw.text((x+8, y+4), label, font=font, fill='white')
        if value is not None: draw.text((x+8, y+26), f'{value:.2f} deg', font=small, fill='white')
        if frame is None: continue
        points = [(x+(p[0]-crop[0])*scale, y+50+(p[1]-crop[1])*scale) for p in xy(frame)]
        draw.line(points, fill='white', width=2)
        for j, (px, py), color in zip(JOINTS, points, ('#82d9fa', '#ffbd64', '#de9df6')):
            draw.line((px-9,py,px+9,py),fill=color,width=3);draw.line((px,py-9,px,py+9),fill=color,width=3)
            draw.text((px+10,py-22),j,font=small,fill=color,stroke_width=1,stroke_fill='black')
    chart.save(OUT/'comparison.png')
    publish(diagnosis)
    for path, expected in protected.items(): assert sha(ROOT/path) == expected, path
    check_freeze()
    write(OUT/'verification.json', {'checked_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'original_c_state_identical': True, 'protected_files_unchanged': len(protected),
        'frozen_ab_and_v5_unchanged': True, 'all_120_raw_and_v5_frames_reused_exactly': True,
        'pending_review': {'dataset_id': DATASET, 'revision': new_state['revision'], 'confirmed': 0, 'sample_count': 1},
        'independent_angle_check_passed': True, 'human_confirmation_performed_by_agent': False})
    write(OUT/'receipt.json', {'assets': {p.name: sha(p) for p in OUT.iterdir() if p.is_file()}})
    print(json.dumps({k: diagnosis[k] for k in ('original_reference_angle', 'proposed_reference_angle', 'model_angle',
        'original_absolute_error', 'provisional_absolute_error', 'signed_geometric_contributions_deg', 'proposal_elbow_sensitivity')}, indent=2))
    print('Ready: separate pending single-frame review; original C and v5 unchanged.')


def publish(d):
    rows = ''.join(f'<tr><td>{name}</td><td>{html.escape(str(d["original_frame"]["joints"][j]["xy"]))}</td><td>{html.escape(str(d["proposal"]["joints"][j]["xy"]))}</td><td>{d["original_distance_px"][j]:.2f}</td><td>{d["provisional_distance_px"][j]:.2f}</td></tr>' for j,name in zip(JOINTS, ('肩','肘','腕')))
    body = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>C 段 #85 诊断</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1080px;margin:32px auto;padding:0 24px;color:#1d2939}}h1,h2{{line-height:1.3}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border:1px solid #cbd5e1;text-align:left}}img{{max-width:100%;height:auto}}.note{{padding:18px;background:#fff4d9;border-left:4px solid #dc9413}}</style>
<h1>C 段 #85：参考点诊断与待复核建议</h1><p>原片 {d['source_t']:.4f} 秒 · {html.escape(d['created_at'])}</p>
<p class="note"><strong>AI 修正建议尚未人工确认。</strong>这是查看算法误差后的诊断，不能作为独立精度验证。原 C 段 15/15 人工记录和冻结 v5 原始输出完整保留。</p>
<h2>判断</h2><p>原肘点更靠近上方袖子折痕，腕点靠近手掌下缘。结合相邻原图，建议重新核对肘部区域与袖口中心。长袖遮住了真实肘中心，前臂投影很短，不能据此断言算法没有误差。</p>
<p>已排除帧错位、时间戳不一致及肘角公式错误。两版全部 120 帧的已输出角度均通过独立公式复算；#85 在 v5 中因运动门限而未修改，71.5° 是原始 Heavy 预测，不是平滑造成。</p>
<h2>参考变化的暂定影响</h2><p>原参考角 {d['original_reference_angle']:.2f}°；AI 建议参考角 {d['proposed_reference_angle']:.2f}°。未平滑 Heavy 和冻结 v5 都保持 {d['model_angle']:.2f}°。若用户认可建议，本帧对照误差将从 {d['original_absolute_error']:.2f}° 变为 {d['provisional_absolute_error']:.2f}°；这反映参考变化，不代表算法提升。</p>
<table><tr><th>关节</th><th>原人工点（px）</th><th>待确认 AI 点（px）</th><th>原定位差（px）</th><th>暂定定位差（px）</th></tr>{rows}</table>
<p>肩点保持原人工值；肘、腕的主观不确定半径分别为 20、12 px。AI 建议下的前臂投影只有 {d['projected_forearm_length_px']['proposal']:.2f} px；将肘点沿单一轴移动 ±4 px，参考角即可变化至 {min(x['reference_angle'] for x in d['proposal_elbow_sensitivity']):.2f}°–{max(x['reference_angle'] for x in d['proposal_elbow_sensitivity']):.2f}°。这是敏感性示例，不是置信区间。</p>
<h2>同尺度原图对照</h2><p>左上原图；右上原人工点；左下 AI 待确认建议；右下冻结算法。蓝/橙/紫分别为肩/肘/腕。</p><img src="comparison.png" alt="原图、原人工参考、待确认 AI 建议与冻结算法对照">
<h2>相邻原图</h2><img src="raw-neighbors.png" alt="第 79、81、83、84、85、86、87、89、91 帧的原始右臂区域">
<h2>继续复核</h2><p>在应用中选择“C 段 #85 · 诊断后单帧复核（原记录保留）”，核对三个点并确认这一帧，填写姓名后点击“完成人工复核”。看不清时请标为不确定。新记录单独保存，原记录不覆盖。</p>
<p>机器可读证据：<a href="diagnosis.json">诊断</a> · <a href="verification.json">保留校验</a> · <a href="state-before.json">原 C 段状态</a></p></html>'''
    (OUT/'report.html').write_text(body, encoding='utf-8')


if __name__ == '__main__':
    main()
