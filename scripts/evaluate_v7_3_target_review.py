"""Evaluate the 17-target re-review, preserving history and deduplicating joints."""
from pathlib import Path
from copy import deepcopy
import argparse
import html
import json
import shutil
import sys
import numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_v7_3_target_review import OUT as PACKET,V73,GROUPS,UI,verify as verify_prior,validate_labels,read,write,digest,now
from scripts.run_joint_availability_v7_3 import FIELDS,CN,metrics


def verify():
    data=verify_prior()
    for p,h in read(PACKET/'receipt.json')['assets'].items():assert digest(PACKET/p)==h,p
    m=read(V73/'target-review-17-manifest.json')
    assert digest(V73/'target-review-17-manifest.json')==read(PACKET/'receipt.json')['selection_manifest_sha256']
    assert digest(ROOT/'scripts/build_v7_3_target_review.py')==m['builder_sha256']
    assert digest(UI)==m['ui_sha256']
    assert digest(V73/'evaluation.json')==m['v7_3_evaluation_sha256']
    return data


def scored(row):
    r=deepcopy(row);known=r['human_status'] in ('visible','occluded','out_of_frame');expected=r['human_status']=='visible'
    r['improvement_vs_v7_2']=known and r['available']['v7_2']!=expected and r['available']['v7_3']==expected
    r['regression_vs_v7_2']=known and r['available']['v7_2']==expected and r['available']['v7_3']!=expected
    r['remaining_conflict']=known and r['available']['v7_3']!=expected
    return r


def compare(labels,models):
    rows=[]
    for f in labels['frames']:
        j=f['target_joint'];h=f['joints'][j];p=models[f['clip_id']][f['frame_index']];assert p['t']==f['t']
        xy=np.array(p['landmarks'][int(j)][:2])*[f['width'],f['height']]
        rows.append(scored(dict(clip_id=f['clip_id'],index=f['frame_index'],t=f['t'],joint=int(j),joint_name=CN[int(j)],group_id=f['group_id'],
            human_status=h['status'],human_xy=h['xy'],human_uncertainty_px=h['uncertainty_px'],human_note=f.get('note',''),
            available={v:p[field][j]['review_available'] for v,field in FIELDS.items()},model_xy=xy.tolist(),
            coordinate_error_px=float(np.linalg.norm(xy-h['xy'])) if h['status']=='visible' else None,
            reasons={v:p[field][j]['reasons'] for v,field in FIELDS.items()},raw_image='../target-human-review-17/'+f['image'])))
    return rows


def merge_latest(previous,current):
    identity=lambda r:(r['clip_id'],r['index'],r['joint'])
    if len({identity(r) for r in previous})!=len(previous) or len({identity(r) for r in current})!=len(current):raise ValueError('Duplicate target within one review batch')
    merged={identity(r):scored(r) for r in previous};history=[]
    for row in current:
        k=identity(row)
        if k in merged:
            old=merged[k]
            conflict=old['human_status']!='uncertain' and row['human_status']!='uncertain' and old['human_status']!=row['human_status']
            history.append(dict(clip_id=k[0],index=k[1],joint=k[2],previous=deepcopy(old),latest=deepcopy(row),definite_status_conflict=conflict))
            if conflict:raise ValueError('Conflicting definite human labels require adjudication: '+str(k))
        merged[k]=scored(row)
    return list(merged.values()),history


def render(rows,dest):
    cards=[]
    for r in rows:
        crop=(550,150,1250,800) if r['clip_id']=='anazo-self-occlusion' else (200,300,700,780)
        raw=Image.open(dest/r['raw_image']).convert('RGB').crop(crop);scale=min(384/raw.width,400/raw.height)
        raw=raw.resize((round(raw.width*scale),round(raw.height*scale)));offset=(400-raw.width)//2
        def pt(xy):return (offset+(xy[0]-crop[0])*scale,32+(xy[1]-crop[1])*scale)
        card=Image.new('RGB',(1200,500),'#18242d')
        for c,title in enumerate(('Human reference','V7.2 displayed point','V7.3 displayed point')):
            panel=Image.new('RGB',(400,500),'#18242d');panel.paste(raw,(offset,32));d=ImageDraw.Draw(panel)
            d.text((8,8),title,fill='white')
            if r['human_xy']:
                x,y=pt(r['human_xy']);d.line([(x-5,y),(x+5,y)],fill='#ff7fbc',width=2);d.line([(x,y-5),(x,y+5)],fill='#ff7fbc',width=2)
            if c and r['available']['v7_2' if c==1 else 'v7_3']:
                x,y=pt(r['model_xy']);d.ellipse((x-4,y-4,x+4,y+4),outline='#64d1b0',width=2)
            d.text((8,442),f'{r["clip_id"]} #{r["index"]} | joint {r["joint"]}',fill='white')
            d.text((8,465),'Human: '+r['human_status'] if not c else ('Shown' if r['available']['v7_2' if c==1 else 'v7_3'] else 'Hidden'),fill='white')
            card.paste(panel,(400*c,0))
        name=f'{r["clip_id"]}-{r["index"]:03d}-{r["joint"]}.jpg';card.save(dest/'images'/name,quality=95)
        r['comparison_image']='images/'+name;cards.append(card)
    for i in range(0,len(cards),4):
        batch=cards[i:i+4];sheet=Image.new('RGB',(1200,500*len(batch)))
        for n,card in enumerate(batch):sheet.paste(card,(0,500*n))
        sheet.save(dest/'images'/f'contact-{i//4}.jpg',quality=94)


def main(path):
    verify();labels=validate_labels(read(path),read(PACKET/'labels-template.json'));sha=digest(path)
    dest=V73/('target-human-evaluation-'+sha[:12]);dest.mkdir(exist_ok=False);(dest/'images').mkdir()
    shutil.copyfile(path,dest/'human-review.json')
    models={cid:read(V73/cid/'frames.json')['frames'] for cid in {f['clip_id'] for f in labels['frames']}}
    rows=compare(labels,models);assert len(rows)==17
    previous=read(V73/'evaluation.json')['rows'];combined,history=merge_latest(previous,rows)
    assert len(previous)==128 and len(combined)==142 and len(history)==3
    assert all(h['previous']['human_status']=='uncertain' for h in history)
    render(rows,dest)
    groups={g['id']:[r for r in rows if r['group_id']==g['id']] for g in GROUPS}
    coordinates={key:dict(visible_n=len(v),mean_px=float(np.mean([r['coordinate_error_px'] for r in v])) if v else None,
        max_px=max((r['coordinate_error_px'] for r in v),default=None),unchanged_across_versions=True)
        for key,group in groups.items() for v in [[r for r in group if r['human_status']=='visible']]}
    result=dict(status='HUMAN_REVIEW_EVALUATED_DEVELOPMENT_ONLY',evaluated_utc=now(),human_review_sha256=sha,reviewer=labels['reviewer'],
        template_sha256=digest(PACKET/'labels-template.json'),evaluator_sha256=digest(Path(__file__)),
        prior_evaluation_sha256=digest(V73/'evaluation.json'),prior_latest_human_sha256=digest(V73/'human-review-targets.json'),
        summary=metrics(rows),by_group={k:metrics(v) for k,v in groups.items()},combined_summary=metrics(combined),
        rows=rows,combined_rows=combined,repeated_target_history=history,coordinate_diagnostics=coordinates,
        prior_targets=128,submitted_targets=17,new_unique_targets=14,repeated_targets=3,combined_unique_targets=142,
        submitted_gains=sum(r['improvement_vs_v7_2'] for r in rows),submitted_regressions=sum(r['regression_vs_v7_2'] for r in rows),
        combined_gains=sum(r['improvement_vs_v7_2'] for r in combined),combined_regressions=sum(r['regression_vs_v7_2'] for r in combined),
        combined_snapshot_policy='Latest human review per joint/frame; prior reference preserved separately. No double counting.',
        policy_changed=False,production_promoted=False,coordinates_changed=False,
        limits=['Seen development targets, not independent validation; ordinary reviewer, no verified coach qualification.',
            'Human-visible reference supports eligibility, not precise model localization or measurement approval.',
            '154-156 now human-visible; 157-160 remain uncertain. Exact recovery onset before 153 not established.',
            'No inference rerun or rule changes; previous evaluation remains frozen under its original labels.'])
    write(dest/'evaluation.json',result)
    names={'visible':'可见','occluded':'遮挡','uncertain':'不确定','out_of_frame':'出画'}
    def table(summary):
        return '<table><tr><th>版本</th><th>遮挡却显示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但显示（不判对错）</th></tr>'+''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in summary.items() if v in ('v7_2','v7_3'))+'</table>'
    details=''.join(f'<tr><td><a href="{r["comparison_image"]}">{r["clip_id"]} / {r["index"]}</a></td><td>{r["joint_name"]}</td><td>{names[r["human_status"]]}</td><td>{"显示" if r["available"]["v7_2"] else "隐藏"} → {"显示" if r["available"]["v7_3"] else "隐藏"}</td><td>{"改善" if r["improvement_vs_v7_2"] else "退化" if r["regression_vs_v7_2"] else "不确定" if r["human_status"]=="uncertain" else "保持"}</td><td>{"—" if r["coordinate_error_px"] is None else str(round(r["coordinate_error_px"],2))+" px"}</td></tr>' for r in rows)
    # These conclusions are specific to this submitted review, guarded by its actual values.
    assert all(r['human_status']=='visible' for r in rows)
    assert all(r['regression_vs_v7_2'] for r in groups['botong-shoulder'])
    assert all(r['improvement_vs_v7_2'] for r in groups['anazo-elbow'])
    shoulder=coordinates['botong-shoulder'];elbow=coordinates['anazo-elbow']
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>17 帧复核：肩部过度隐藏，肘部恢复获支持</title>
<style>body{{max-width:1300px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border:1px solid #bbc5ca;text-align:left}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>17 帧人工复核：男教练肩部过度隐藏，女教练右肘恢复得到支持</h1>
<p class="note">本次 17 点均为人工可见。男教练左肩 64–77 帧：V7.2 全部显示，V7.3 全部隐藏，新增 14 个误隐藏。女教练右肘 154–156 帧：V7.2 全部隐藏，V7.3 全部显示，3 个恢复点与本次标注一致。这轮只比较冻结结果，没有修改规则。</p>
<h2>肩部是否过度隐藏？是</h2><p>背身风险锁定过宽，压掉了这段人工可见的肩部。结合此前标注，目标应为第 63 帧隐藏、64–77 帧可见、78–80 帧隐藏；这些是验证目标，不能直接把帧号写进通用规则。肩部并非只需整体放宽：63、78、79 帧的遮挡隐藏仍应保留。</p>
<h2>右肘是否恢复过早？这 3 帧没有该证据</h2><p>154–156 帧从上次“不确定”变为此次“可见”，支持 V7.3 在这些帧显示右肘。结合第 153 帧已有可见标注，153–156 连续恢复获得人工支持；157–160 仍为不确定，不能外推。152 帧未有人工标注，因此不能证明 153 就是最早可恢复帧。</p>
<h2>本批 17 点</h2>{table(result['summary'])}
<h2>合并后 142 个不重复关节点</h2>{table(result['combined_summary'])}
<p>128 个旧目标 + 14 个新增肩部目标 = 142 个目标；右肘 3 点作为重复复核更新当前统计，不重复加数。当前 65 可见、61 遮挡、16 不确定。相对 V7.2，V7.3 共 {result['combined_gains']} 个改善、{result['combined_regressions']} 个退化；明确错误总数 17 → 24，增加 7 个。此前“无新增明确退化”只适用于当时的 128 点标注，不能沿用到扩充后的复核结果。</p>
<p>旧标注、旧报告保持原文件不变，完整新旧历史存于 evaluation.json 的 repeated_target_history。本次复核者为普通标注者 Boris；不是经过资质核验的教练评审，也不是独立测试集准确率。</p>
<h2>定位与显示资格分开看</h2><p>两版坐标没有变化。男教练这 14 个肩点距人工点平均 {shoulder['mean_px']:.2f} px，最大 {shoulder['max_px']:.2f} px；女教练这 3 个肘点平均 {elbow['mean_px']:.2f} px，最大 {elbow['max_px']:.2f} px。可见标签不代表模型点足够准确；本次没有授权自动测量。</p>
<h2>逐点对比</h2><p>点击帧号查看原图、人工粉色十字与模型绿色圆点。模型隐藏时不绘制模型点；坐标距离仍用于诊断，不比较不同可见子集来宣称定位改善。</p><table><tr><th>视频 / 帧</th><th>关节</th><th>人工状态</th><th>V7.2 → V7.3</th><th>相对变化</th><th>原模型坐标距离</th></tr>{details}</table>
<h2>下一步建议</h2><p>保留右肘恢复路径和女教练肩部已有改善，优先修正男教练肩部背身锁定的解除条件；以 63/64 和 77/78 边界验证能否恢复中段可见点，同时保留两端遮挡隐藏与短片段过滤。V7.3 暂不整体接入默认工作台。</p>
<p><a href="evaluation.json">完整评估与重复标注历史</a> · <a href="human-review.json">此次原始人工标注</a> · <a href="../index.html">冻结的 V7.3 开发报告与视频</a> · <a href="validation.json">本次校验</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    verify();assert digest(path)==sha==digest(dest/'human-review.json')
    write(dest/'validation.json',dict(status='PASS',review_identity_and_attestation_valid=True,raw_images_verified=True,
        labels_byte_exact=True,previous_labels_and_frozen_models_unchanged=True,submitted_targets=17,new_unique_targets=14,
        repeated_targets=3,combined_unique_targets=142,definite_repeat_conflicts=0,uncertain_excluded_from_binary_errors=True,policy_changed=False))
    write(dest/'receipt.json',dict(assets={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file()}))
    print(dest/'index.html');print(json.dumps(dict(summary=result['summary'],combined=result['combined_summary'],coordinates=coordinates,
        gains=result['combined_gains'],regressions=result['combined_regressions']),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('labels',type=Path);main(parser.parse_args().labels)

