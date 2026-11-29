"""Prepare an isolated C #119 AI reference audit, preserving frozen runs and #85."""
from copy import deepcopy
from datetime import datetime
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
from backend.arm_validation import JOINTS, load_state, validate_frames
from scripts.prepare_teaching_v5_holdout import check_freeze, read, sha, write
from scripts.prepare_c85_diagnosis import angle, xy

QA = ROOT/'data/qa'
OUT = QA/'teaching-c119-diagnosis'
PARENT, EARLIER, DATASET = 'teaching-v5-holdout-v1', 'teaching-c85-review-v1', 'teaching-c119-review-v1'
SOURCE = QA/f'arm-validation-{PARENT}'
SOURCE_V5 = QA/f'arm-validation-{PARENT}-comparison'
TARGET = QA/f'arm-validation-{DATASET}'
COMPARISON = QA/f'arm-validation-{DATASET}-comparison'
EXPECTED = {PARENT: '31e2bc9ee7ddb497fdf92c9a8d8e6572ccb0a65fed21166b239eede877fce06e',
            EARLIER: '4f9d6004cd3fc3db6956b78837cd4f5fb8b258e40ce119f11e07130845beece3'}


def main():
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    assert not TARGET.exists() and not COMPARISON.exists() and not (OUT/'plan.json').exists(), 'Do not overwrite an existing review.'
    OUT.mkdir(exist_ok=True)
    frozen = check_freeze()
    states = {name: load_state(name) for name in EXPECTED}
    for name, state in states.items():
        assert state['revision'] == EXPECTED[name] and state['kind'] == 'human' and state['human_attestation']
        assert state['summary']['confirmed'] == state['summary']['sample_count']
    original = read(SOURCE/'ai-reference.json')
    review = read(SOURCE/'review.json')
    old = next(f for f in review['frames'] if f['index'] == 119)
    source_frame = next(f for f in original['frames'] if f['index'] == 119)
    assert old['joints']['elbow']['xy'] == [830.7, 643.5]
    raw, stable = read(SOURCE/'result.json'), read(SOURCE_V5/'result.json')
    assert len(raw['frames']) == len(stable['frames']) == 120
    assert raw['frames'][119]['landmarks'] == stable['frames'][119]['landmarks']
    assert raw['frames'][119]['angle'] == stable['frames'][119]['angle'] == 39.3
    assert stable['frames'][119]['stabilization']['reason'] == 'endpoint'
    protected = {**frozen['protected_hashes'], **frozen['code_sha256']}
    for folder in [SOURCE, SOURCE_V5, QA/f'arm-validation-{EARLIER}', QA/f'arm-validation-{EARLIER}-comparison',
                   QA/'teaching-c85-diagnosis/checks/4f9d6004cd3f']:
        protected.update({str(p.relative_to(ROOT)): sha(p) for p in folder.iterdir() if p.is_file()})
    protected['data/qa/teaching-v5-holdout/freeze.json'] = sha(QA/'teaching-v5-holdout/freeze.json')
    created = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    write(OUT/'plan.json', {'created_at': created, 'parent_dataset': PARENT, 'frame': 119,
        'bound_revisions': EXPECTED, 'protected_hashes': protected, 'script_sha256': sha(Path(__file__)),
        'policy': 'Inspect native images and independently verify angles; no new inference, endpoint extrapolation, smoothing change or replacement of completed reviews. Separate AI proposal requiring user confirmation.',
        'prior_model_exposure': True, 'human_attestation': False})
    for name, label in ((PARENT, 'original-c'), (EARLIER, 'confirmed-85')):
        write(OUT/f'{label}-state-before.json', states[name])
        shutil.copy2(QA/f'arm-validation-{name}'/'review.json', OUT/f'{label}-review-before.json')
    shutil.copy2(SOURCE/'result.json', OUT/'raw-heavy-before.json')
    shutil.copy2(SOURCE_V5/'result.json', OUT/'frozen-v5-before.json')

    # Decode the native sequence once: exact frame bytes and timestamps, no
    # optical-flow interpolation or extension beyond the frozen 120-frame clip.
    selected = (107,110,113,114,115,116,117,118,119)
    cap = cv2.VideoCapture(str(SOURCE/'video.mp4'))
    images, timestamps = {}, []
    while True:
        ok, bgr = cap.read()
        if not ok: break
        i = len(timestamps); timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC)/1000)
        if i in selected: images[i] = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    image = Image.open(SOURCE/'frame-119.png').convert('RGB')
    assert len(timestamps) == 120 and image.tobytes() == images[119].tobytes()
    assert abs(timestamps[119]-source_frame['t']) < .001
    for run in (raw, stable):
        for i, f in enumerate(run['frames']):
            assert abs(timestamps[i]-f['t']) < .001
            if f['angle'] is not None: assert round(angle(xy(f)), 1) == f['angle']

    # Visual estimate from the enlarged native sleeve contour and neighbors.
    # Keep the user's shoulder and blurred wrist untouched; do not move them
    # toward the model. No coordinate search using error as an objective.
    proposal = deepcopy(old)
    proposal['joints']['elbow'] = {'status':'visible', 'xy':[842.0,676.0], 'uncertainty_px':22.0}
    proposal['confirmed'] = False
    proposal['note'] = ('#119 事后诊断 AI 建议，待本人确认：原肘点 (830.7,643.5) 靠近上方袖子折痕，'
        '暂移至下方肘部区域 (842,676)，主观不确定半径 22 像素；肩、腕沿用原人工点。'
        '长袖遮住肘中心，腕部有明显拖影，看不清请标“不确定”。已查看算法结果，非独立验证。'
        '原 C 段、已确认 #85 与冻结 v5 均保留，本入口只保存 #119 单独复核。')
    write(OUT/'visual-proposal.json', {'created_at':created, 'kind':'ai', 'human_attestation':False,
        'prior_model_exposure':True, 'method':'Visual native-image contour estimate with prior model exposure; only elbow moved.', 'frames':[proposal]})
    old_angle, new_angle = angle(xy(old)), angle(xy(proposal))
    prediction = raw['frames'][119]
    contributions = dict.fromkeys(JOINTS, 0.)
    for order in itertools.permutations(range(3)):
        points = deepcopy(xy(old))
        for k in order:
            previous = angle(points); points[k] = xy(prediction)[k]
            contributions[JOINTS[k]] += (angle(points)-previous)/6
    assert math.isclose(sum(contributions.values()), angle(xy(prediction))-old_angle, abs_tol=1e-9)
    sensitivity = []
    for dx,dy in ((-4,0),(4,0),(0,-4),(0,4)):
        points = deepcopy(xy(proposal)); points[1] = [points[1][0]+dx,points[1][1]+dy]
        sensitivity.append({'elbow_offset_px':[dx,dy], 'reference_angle':angle(points), 'absolute_error':abs(39.3-angle(points))})
    diagnosis = {'created_at':created, 'dataset_id':DATASET, 'frame':119, 'source_t':source_frame['source_t'],
        'parent_revision':states[PARENT]['revision'], 'preserved_85_revision':states[EARLIER]['revision'],
        'original_frame':old, 'proposal':proposal, 'original_reference_angle':old_angle,
        'proposed_reference_angle':new_angle, 'model_angle':39.3,
        'original_absolute_error':abs(39.3-old_angle), 'provisional_absolute_error':abs(39.3-new_angle),
        'original_distance_px':{j:math.dist(old['joints'][j]['xy'],prediction['joints'][j]['xy']) for j in JOINTS},
        'provisional_distance_px':{j:math.dist(proposal['joints'][j]['xy'],prediction['joints'][j]['xy']) for j in JOINTS},
        'signed_geometric_contributions_deg':contributions,
        'attribution_limit':'Mean coordinate-substitution contribution across 6 orders; geometry, not anatomical truth.',
        'hypothetical_elbow_sensitivity':sensitivity, 'sensitivity_is_not_confidence_interval':True,
        'checks':{'native_frame_bytes_match':True,'all_120_timestamps_match':True,'all_valid_angles_recomputed':True,
                  'raw_v5_frame_119_identical':True,'v5_reason':'endpoint'},
        'neighbors':[{'index':i,'angle':raw['frames'][i]['angle'],'joints':raw['frames'][i]['joints']} for i in range(107,120)],
        'finding':'Saved elbow is near the upper sleeve crease; lower elbow region is more plausible from native contours. Clothed elbow center and motion-blurred wrist remain uncertain. No synchronization/formula bug or v5 smoothing change found; residual algorithm error cannot be excluded.',
        'prior_model_exposure':True,'human_confirmation_required':True,'production_promoted':False,
        'original_reviews_and_algorithm_modified':False}
    write(OUT/'diagnosis.json', diagnosis)
    TARGET.mkdir(); COMPARISON.mkdir()
    seed = deepcopy(original)
    seed.update(dataset_id=DATASET,created_at=created,kind='ai',human_attestation=False,prior_model_exposure=True,
        parent_dataset_id=PARENT,parent_revision=states[PARENT]['revision'],preserved_85_revision=states[EARLIER]['revision'],
        review_protocol='posthoc_reference_audit',reference_method='Post-model visual elbow correction proposal',
        crop=[780,520,980,735],frames=[{**source_frame,**proposal}])
    seed.pop('ai_reference_completed_at',None)
    seed['selection'] = {'method':'Post-hoc audit of C #119 after the separately confirmed #85 revision', 'sample_indices':[119],
        'description':'C 段 #119 单独复核：AI 建议下移肘点至肘部区域，肩、腕沿用原人工点。长袖和腕部拖影使定位不确定，看不清请标不确定。原 C 段 15/15、已确认 #85 和冻结 v5 均保留，本次保存不会覆盖它们。',
        'evaluation_scope':'查看误差后的参考修正，非独立测试。Heavy 与 v5 均复用原始冻结输出；误差变化来自参考变化，不是算法改善。'}
    validate_frames(seed['frames'],seed)
    write(TARGET/'ai-reference.json',seed)
    for name in ('video.mp4','frame-119.png'): shutil.copy2(SOURCE/name,TARGET/name)
    write(TARGET/'freeze.json',{'created_at':created,'plan_sha256':sha(OUT/'plan.json'),'bound_revisions':EXPECTED,
        'parent_review_sha256':sha(SOURCE/'review.json'),'confirmed_85_review_sha256':sha(QA/f'arm-validation-{EARLIER}'/'review.json'),
        'original_raw_sha256':sha(SOURCE/'result.json'),'original_v5_sha256':sha(SOURCE_V5/'result.json'),
        'frozen_v5_manifest_sha256':sha(QA/'teaching-v5-holdout/freeze.json'),'prior_model_exposure':True})
    baseline = deepcopy(raw)
    baseline.update(dataset_id=DATASET,ai_reference_sha256=sha(TARGET/'ai-reference.json'),original_run_sha256=sha(SOURCE/'result.json'))
    write(TARGET/'result.json',baseline)
    candidate = deepcopy(stable)
    candidate.update(dataset_id=DATASET,baseline_run_sha256=sha(TARGET/'result.json'),ai_reference_sha256=sha(TARGET/'ai-reference.json'),
        original_run_sha256=sha(SOURCE_V5/'result.json'),evaluation_scope=seed['selection']['evaluation_scope'])
    write(COMPARISON/'result.json',candidate)
    write(COMPARISON/'diagnostic-input.json',{'parent_dataset':PARENT,'original_raw_sha256':sha(SOURCE/'result.json'),
        'original_v5_sha256':sha(SOURCE_V5/'result.json'),'all_120_frames_reused_exactly':True,'diagnosis_sha256':sha(OUT/'diagnosis.json')})
    for folder in (TARGET,COMPARISON):
        write(folder/'receipt.json',{'assets':{p.name:sha(p) for p in folder.iterdir() if p.is_file()}})
    state = load_state(DATASET)
    assert state['kind']=='ai' and not state['human_attestation'] and state['summary']['confirmed']==0 and state['summary']['sample_count']==1
    assert math.isclose(state['summary']['comparisons'][0]['angle_error'],diagnosis['provisional_absolute_error'],abs_tol=1e-9)
    assert baseline['frames']==raw['frames'] and candidate['frames']==stable['frames']
    write(OUT/'state-ai.json',state)

    # Measured coordinate overlays on native image pixels, with identical scales.
    crop=(780,525,980,730);scale=3;pw,ph=600,665
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',20);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    sheet=Image.new('RGB',(1800,1965),'#14212d');draw=ImageDraw.Draw(sheet)
    for n,i in enumerate(selected):
        x,y=n%3*600,n//3*655;sheet.paste(images[i].crop(crop).resize((600,615)),(x,y+40))
        draw.text((x+10,y+6),f'#{i} / {timestamps[i]:.3f}s',font=font,fill='white')
    sheet.save(OUT/'raw-neighbors.png')
    chart=Image.new('RGB',(pw*2,ph*2),'#14212d');draw=ImageDraw.Draw(chart)
    panels=[('Raw image (no points)',None,None),('Saved human reference',old,old_angle),
            ('AI elbow proposal - NOT CONFIRMED',proposal,new_angle),('Heavy = frozen v5 (unchanged)',prediction,39.3)]
    for n,(label,f,value) in enumerate(panels):
        x,y=n%2*pw,n//2*ph;chart.paste(image.crop(crop).resize((600,615)),(x,y+50));draw.text((x+8,y+4),label,font=font,fill='white')
        if value is not None:draw.text((x+8,y+28),f'{value:.2f} deg',font=small,fill='white')
        if f is None:continue
        points=[(x+(p[0]-crop[0])*scale,y+50+(p[1]-crop[1])*scale) for p in xy(f)]
        draw.line(points,fill='white',width=2)
        for j,(px,py),color in zip(JOINTS,points,('#82d9fa','#ffbd64','#de9df6')):
            draw.line((px-9,py,px+9,py),fill=color,width=3);draw.line((px,py-9,px,py+9),fill=color,width=3)
            draw.text((px+10,py-22),j,font=small,fill=color,stroke_width=1,stroke_fill='black')
    chart.save(OUT/'comparison.png')
    publish(diagnosis)
    for path,digest in protected.items():assert sha(ROOT/path)==digest,path
    check_freeze()
    for name,old_state in states.items():assert load_state(name)==old_state
    write(OUT/'verification.json',{'checked_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'original_c_and_confirmed_85_unchanged':True,'protected_files_unchanged':len(protected),'frozen_v5_and_ab_unchanged':True,
        'raw_and_v5_all_120_frames_reused_exactly':True,'independent_angle_and_time_checks_passed':True,
        'pending_review':{'dataset_id':DATASET,'revision':state['revision'],'confirmed':0,'sample_count':1},
        'human_confirmation_performed_by_agent':False})
    write(OUT/'receipt.json',{'assets':{p.name:sha(p) for p in OUT.iterdir() if p.is_file()}})
    print(json.dumps({k:diagnosis[k] for k in ('original_reference_angle','proposed_reference_angle','model_angle','original_absolute_error','provisional_absolute_error','original_distance_px','provisional_distance_px','signed_geometric_contributions_deg')},indent=2))
    print('Ready: pending C #119 only; frozen v5, original C and confirmed #85 preserved.')


def publish(d):
    rows=''.join(f'<tr><td>{label}</td><td>{html.escape(str(d["original_frame"]["joints"][j]["xy"]))}</td><td>{html.escape(str(d["proposal"]["joints"][j]["xy"]))}</td><td>{d["original_distance_px"][j]:.2f}</td><td>{d["provisional_distance_px"][j]:.2f}</td></tr>' for j,label in zip(JOINTS,('肩','肘','腕')))
    body=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>C 段 #119 诊断</title>
<style>body{{font:16px/1.7 system-ui,sans-serif;max-width:1080px;margin:32px auto;padding:0 24px;color:#1d2939}}table{{border-collapse:collapse;width:100%}}td,th{{padding:10px;border:1px solid #cbd5e1;text-align:left}}img{{max-width:100%;height:auto}}.note{{padding:18px;background:#fff4d9}}</style>
<h1>C 段 #119：肘参考点诊断与待复核建议</h1><p>原片 {d['source_t']:.6f} 秒 · {html.escape(d['created_at'])}</p>
<p class="note"><strong>AI 修正建议尚未人工确认。</strong>已查看算法误差后的同片诊断，不能作为独立精度验证。原 C 段 15/15、已确认 #85 及冻结 v5 全部保留。</p>
<h2>诊断依据</h2><p>原肘点 (830.7,643.5) 靠近上方袖子折痕。结合原图和相邻帧，下方肘部区域更合理，暂建议 (842,676)，主观不确定半径仍为 22 px。肩、腕沿用用户人工点；腕部拖影明显，请一并核对。长袖遮住真实肘中心，不能仅凭误差缩小断言算法准确。</p>
<p>已核对原始视频解码，帧号、时间戳及角度公式正常。#119 是片段最后一帧，v5 的 endpoint 规则保留原预测；两版均为 39.3°。本轮未改变片段边界，也未外推未来帧。</p>
<h2>修正建议的暂定影响</h2><p>原参考角 {d['original_reference_angle']:.2f}°；AI 建议参考角 {d['proposed_reference_angle']:.2f}°。两版算法角保持 {d['model_angle']:.2f}°。若用户认可本建议，角度误差将从 {d['original_absolute_error']:.2f}° 变为 {d['provisional_absolute_error']:.2f}°；这是参考修正后的差值，不是算法改善。</p>
<table><tr><th>关节</th><th>原人工点 px</th><th>AI 建议 px</th><th>原定位差 px</th><th>暂定定位差 px</th></tr>{rows}</table>
<p>仅让建议肘点沿单轴移动 ±4 px，参考角约在 {min(x['reference_angle'] for x in d['hypothetical_elbow_sensitivity']):.2f}°–{max(x['reference_angle'] for x in d['hypothetical_elbow_sensitivity']):.2f}° 之间变化；这是敏感性示例，不是统计置信区间。算法残余定位偏差仍可能存在。</p>
<h2>同尺度原图对照</h2><p>左上原图；右上原人工点；左下 AI 待确认建议；右下冻结算法。蓝/橙/紫分别为肩/肘/腕。</p><img src="comparison.png" alt="原图与人工、AI、冻结算法坐标对照">
<h2>相邻原图</h2><img src="raw-neighbors.png" alt="107、110、113 至 119 帧原始右臂区域">
<h2>继续复核</h2><p>在应用中选择“C 段 #119 · 诊断后单帧复核（原记录保留）”，核对三个点并确认这一帧，填写姓名后点击“完成人工复核”。看不清请标为不确定。本入口只保存独立 #119 记录，原 C 段和 #85 不覆盖；完成前不报告修正后的正式合并精度。</p>
<p><a href="diagnosis.json">机器可读诊断</a> · <a href="verification.json">保留校验</a> · <a href="original-c-state-before.json">原 C 状态</a> · <a href="confirmed-85-state-before.json">已确认 #85 状态</a></p></html>'''
    (OUT/'report.html').write_text(body,encoding='utf-8')


if __name__=='__main__':main()
