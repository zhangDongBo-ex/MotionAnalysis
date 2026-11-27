"""Publish explicitly AI-only visual triage without modifying blind human references."""
from collections import Counter
from copy import deepcopy
import html
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import DATASET, FREEZE, OUT, digest, read, write, verify_hashes

OBSERVATIONS = ROOT/'annotations/independent-v1-ai-observations.json'
CRITERIA = ROOT/'validation/ai-review-criteria.json'


def expand_observations(observations, template):
    if observations['dataset_sha256'] != template['dataset_sha256']:
        raise ValueError('AI observations refer to another dataset')
    if observations['human_attestation'] is not False or observations['reviewer_type'] != 'AI':
        raise ValueError('This report must remain explicitly AI-only')
    rows = []
    for frame in template['frames']:
        groups = [g for g in observations['groups'] if g['clip_id'] == frame['clip_id']
                  and g['range'][0] <= frame['frame_index'] <= g['range'][1]]
        if len(groups) != 1:
            raise ValueError(f'Exactly one visual triage record required: {frame["key"]}')
        g = groups[0]
        rows.append({k: deepcopy(frame[k]) for k in
                     ('key','clip_id','frame_index','t','source_sha256','image_sha256','image','width','height')})
        rows[-1].update({k: deepcopy(g[k]) for k in ('phase','priority','rules','observation','next_check')})
        rows[-1].update(status='AI_TRIAGED_NOT_HUMAN_LABELLED', coordinate_labels=None,
                        technique_verdict='NOT_SCORED', anatomical_accuracy='NOT_ESTABLISHED',
                        human_review_required=True)
    return rows


def main():
    import cv2
    verify_hashes(read(FREEZE))
    receipt = read(OUT/'review-receipt.json')
    packet = OUT/'human-review'
    if digest(DATASET) != receipt['dataset_sha256'] or digest(packet/'labels-template.json') != receipt['template_sha256']:
        raise ValueError('Registered dataset or human template changed')
    if digest(packet/'index.html') != receipt['html_sha256']:
        raise ValueError('Blind review page changed')
    observations, criteria = read(OBSERVATIONS), read(CRITERIA)
    template, dataset, run = read(packet/'labels-template.json'), read(DATASET), read(OUT/'run.json')
    rows = expand_observations(observations, template)
    output = OUT/'ai-review'
    (output/'crops').mkdir(parents=True, exist_ok=True)
    crop_boxes = {'exercises-60':[200,0,1050,1080], 'famly-50':[1480,400,1920,950],
                  'shuttle-60':[240,100,1230,1050]}
    for spec in dataset['clips']:
        folder = OUT/'results'/spec['id']
        summary = next(r for r in run['clips'] if r['id']==spec['id'])
        for name in ('baseline','candidate'):
            if digest(folder/f'{name}.json') != summary['artifact_sha256'][f'{name}.json']:
                raise ValueError('Prediction artifact changed')
        baseline, candidate = read(folder/'baseline.json'), read(folder/'candidate.json')
        for row in [r for r in rows if r['clip_id']==spec['id']]:
            original = packet/row['image']
            if digest(original) != row['image_sha256']:
                raise ValueError('Raw reference image changed')
            i = row['frame_index']
            a, b = baseline['frames'][i], candidate['frames'][i]
            row['system_audit'] = {'baseline_quality': a['quality'], 'candidate_quality': b['quality'],
                'measurement_available': candidate['metrics']['series'][i]['elbow'] is not None,
                'changed_joints': [j for j in range(33) if a['landmarks'] and b['landmarks']
                                   and a['landmarks'][j] != b['landmarks'][j]],
                'image_wrist_applied': b['wrist_observation']['applied']}
            row['crop'] = crop_boxes[spec['id']]
            x0,y0,x1,y1 = row['crop']
            cropped = cv2.imread(str(original))[y0:y1,x0:x1]
            name = f'crops/{spec["id"]}-{i:04d}.jpg'
            if not cv2.imwrite(str(output/name), cropped, [cv2.IMWRITE_JPEG_QUALITY,95]):
                raise ValueError('Could not save report crop')
            row['crop_image'] = name
    report = {k:deepcopy(v) for k,v in observations.items() if k!='groups'}
    report.update(frames=rows, criteria=criteria, frame_count=len(rows), pixel_labels_completed=0,
                  human_verified_frames=0, priority_counts=dict(Counter(r['priority'] for r in rows)),
                  observations_sha256=digest(OBSERVATIONS), criteria_sha256=digest(CRITERIA),
                  blind_template_sha256=receipt['template_sha256'], frozen_algorithm_unchanged=True)
    write(output/'ai-review.json', report)
    esc = html.escape
    source_html = ''.join(f'<li id="{esc(s["id"])}"><a href="{esc(s["url"])}">{esc(s["title"])}</a>'
                         f'<p>{esc(s["use"])}</p><small>{esc(s["limit"])}</small></li>' for s in criteria['sources'])
    criteria_html = ''.join(f'<li><b>{esc(r["id"])} · {esc(r["name"])}</b>：{esc(r["application"])}'
                           f' <small>依据 {esc(" / ".join(r["sources"]))}</small></li>' for r in criteria['criteria'])
    sections = []
    priorities = {'normal':'常规精定位','high':'优先复核画面证据','scope':'先确认动作适用范围'}
    for spec in dataset['clips']:
        selected = [r for r in rows if r['clip_id']==spec['id']]
        cards = []
        for row in selected:
            audit = row['system_audit']
            systems = '程序当前可输出肘角（不代表定位正确）' if audit['measurement_available'] else '程序当前无有效肘角'
            if audit['changed_joints']:
                systems += '；本帧发生肘部修正'
            cards.append(f'<details><summary>帧 {row["frame_index"]} · {row["t"]:.4f}s · {esc(row["phase"])} · {priorities[row["priority"]]}</summary>'
                f'<div class="frame"><a href="../human-review/{esc(row["image"])}"><img loading="lazy" src="{esc(row["crop_image"])}" alt="无模型答案的原帧裁图"></a>'
                f'<div><p><b>原图观察：</b>{esc(row["observation"])}</p><p><b>下一步：</b>{esc(row["next_check"])}</p>'
                f'<p>复核依据：{esc("、".join(row["rules"]))}</p><p class="muted">{esc(systems)}</p>'
                '<p class="muted">AI 视觉初审；未完成六个关节点的像素标注，未评定动作合格。点击图片可看全分辨率源图。</p></div></div></details>')
        comparisons = [f for f in observations['overlay_findings'] if f['clip_id']==spec['id']]
        comparison_html = ''.join(f'<details><summary>查看已检查的模型对照（会显示模型答案）</summary>'
                                 f'<p>{esc(f["finding"])}</p><img class="wide" src="{spec["id"]}-comparison.jpg" '
                                 'alt="蓝圆为原版，红十字为修正版，不是真值"></details>' for f in comparisons)
        sections.append(f'<section><h2>{esc(spec["id"])} · {len(selected)} 帧</h2><p><a href="{esc(spec["url"])}">{esc(spec["title"])}</a></p>'
                        f'{comparison_html}{"".join(cards)}</section>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI 辅助复核 · 教练教学与运动学依据</title><style>
body{font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;color:#19303a;background:#f3f5f6;margin:0}main{max-width:1160px;margin:auto;padding:24px}h1{font-size:27px}h2{font-size:21px}section,.intro{background:white;padding:22px;margin:18px 0;border:1px solid #cbd5da;border-radius:6px}.badge{color:#89500c;font-weight:700}.muted,small{color:#536773}a{color:#155c80}li{margin:12px 0}details{border-top:1px solid #d7dfe3;padding:12px 0}summary{cursor:pointer}.frame{display:grid;grid-template-columns:45% 1fr;gap:20px;padding-top:12px}.frame img{width:100%;max-height:650px;object-fit:contain}.wide{max-width:100%}p{margin:.6em 0}@media(max-width:700px){main{padding:10px}.frame{grid-template-columns:1fr}}
</style><main><h1>AI 辅助复核：教练教学与运动学依据</h1>
<p class="badge">AI 初审已完成 · 真人教练待确认 · 2026-11-26</p>
<div class="intro"><p>已查看 126 帧原图，记录画面限制、阶段候选和下一步核查点。AI 初审不等于 756 个关节点已精确标注，也不构成人工准确率基准。</p>
<p><b>当前结论：</b>保留离线研究。标题遮挡、快速挥拍拖影、人物过小及出画限制了定位判断；第三段为晚点防守演示，不能混作常规头顶高远球评分样本。</p>
<p>本轮未更改模型或融合阈值。三段均未触发腕部修正，不能证明两手接近问题已解决。发生肘部修正的帧仍待独立精定位后判优。</p>
<p><a href="../human-review/index.html">打开独立的空白人工标注页</a> · <a href="ai-review.json">下载可追溯的 AI 初审记录</a></p>
<p class="muted">原始空白包保留不变。若需要盲评，请先完成空白标注再阅读 AI 意见或模型对照。当前复核者为 AI；教练姓名、资格核验、时间、意见均为待填写，未声称获得机构背书。</p></div>
<section><h2>复核标准</h2><ol>__CRITERIA__</ol></section>
__SECTIONS__
<section><h2>资料来源与使用范围</h2><ol>__SOURCES__</ol><p>上述资料是判断框架。对本轮具体画面的意见是 AI 的推断，不代表资料作者对这些视频或本项目的评价。二维形态合理不能证明真实三维关节运动、受力或伤病风险。</p></section></main></html>'''
    page = page.replace('__CRITERIA__',criteria_html).replace('__SECTIONS__',''.join(sections)).replace('__SOURCES__',source_html)
    (output/'index.html').write_text(page,encoding='utf-8')
    write(output/'receipt.json', {'frame_count':len(rows),'human_verified_frames':0,
          'report_sha256':digest(output/'ai-review.json'),'html_sha256':digest(output/'index.html'),
          'frozen_hashes_verified':True,'blind_packet_unchanged':True})
    print(json.dumps({'frames':len(rows),'priority_counts':report['priority_counts'],
                      'report':str(output/'index.html')},ensure_ascii=False))


if __name__=='__main__':
    main()
