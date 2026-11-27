"""Record the user's explicit 78/79 correction in a new immutable reference snapshot."""
from pathlib import Path
from copy import deepcopy
import sys, math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.evaluate_joint_v751_returned_reviews import summary,outcome,FIELDS


def main():
    base=ROOT/'data/qa/joint-availability-v7-5-1'
    returned=base/'returned-review-2faf492c0c-2e3d725e9b'
    dest=returned/'adjudicated-visible-78-79'
    assert not dest.exists(), 'Adjudication already recorded; do not overwrite.'
    for folder,name in [(returned,'receipt.json'),(base,'receipt.json')]:
        for rel,h in read(folder/name)['assets'].items():assert digest(folder/rel)==h,rel
    sources=[returned/'evaluation.json',returned/'boundary-human-reviewed.json',returned/'new_source-human-reviewed.json',base/'entry/evaluation.json',Path(__file__)]
    old=read(base/'entry/evaluation.json');submitted=read(returned/'evaluation.json')
    assert {(c['index'],c['prior_status'],c['submitted_status']) for c in submitted['conflicts']}=={(78,'occluded','visible'),(79,'occluded','visible')}
    decision=dict(recorded_utc=now(),source='Explicit user confirmation in this chat',
        confirmation_question='旧视频第 78、79 帧，是否正式以本次“可见”为准，修订此前“遮挡”的标注？',
        user_reply='是的',scope=dict(clip_id='botong-clear-occlusion',joint=11,frames=[78,79],prior_status='occluded',effective_status='visible'),
        reviewer_source_sha256=digest(returned/'boundary-human-reviewed.json'),
        resolution='CONFIRMED_USE_LATEST_VISIBLE',original_files_preserved=True)
    updates={(r['clip_id'],r['index'],r['joint']):r for r in submitted['boundary']['rows']}
    rows=[];history=[];frames={}
    for r in old['rows']:
        key=(r['clip_id'],r['index'],r['joint']);latest=updates.get(key);source=latest or r
        if r['clip_id'] not in frames:
            p=base/'entry'/r['clip_id']/'frames.json';sources.append(p);frames[r['clip_id']]=read(p)['frames']
        f=frames[r['clip_id']][r['index']];assert abs(f['t']-r['t'])<1e-6
        xy=[f['landmarks'][r['joint']][0]*1920,f['landmarks'][r['joint']][1]*1080] if f['landmarks'] is not None else None
        available={v:f[field][str(r['joint'])]['review_available'] for v,field in FIELDS.items()}
        assert available==r['available']
        row=dict(clip_id=r['clip_id'],index=r['index'],t=r['t'],joint=r['joint'],human_status=source['human_status'],human_xy=source['human_xy'],
            human_uncertainty_px=source.get('human_uncertainty_px'),available=available,
            outcome={v:outcome(source['human_status'],a) for v,a in available.items()},model_xy=xy,
            coordinate_error_px=math.dist(xy,source['human_xy']) if xy is not None and source['human_status']=='visible' else None,
            label_provenance='boundary-human-reviewed.json' if latest else 'frozen-entry-evaluation',
            label_source_sha256=digest(returned/'boundary-human-reviewed.json') if latest else digest(base/'entry/evaluation.json'))
        if latest:
            history.append(dict(clip_id=r['clip_id'],index=r['index'],joint=r['joint'],prior_status=r['human_status'],prior_xy=r['human_xy'],effective_status=latest['human_status'],effective_xy=latest['human_xy'],
                status_changed=r['human_status']!=latest['human_status'],resolution='USER_CONFIRMED_CORRECTION' if latest['status_conflict'] else 'CONSISTENT_REPEAT_LATEST_CLICK'))
        rows.append(row)
    new_rows=deepcopy(submitted['new_source']['rows']);all_rows=rows+new_rows
    assert len(rows)==142 and len(all_rows)==178 and len({(r['clip_id'],r['index'],r['joint']) for r in all_rows})==178
    assert len(history)==4 and sum(h['status_changed'] for h in history)==2
    old_summary=summary(rows);new_summary=summary(new_rows)
    assert old_summary['human_counts']=={'visible':67,'occluded':59,'uncertain':16}
    assert old_summary['versions']['v7_4']['visible_hidden']==12 and old_summary['versions']['v7_5_1']['visible_hidden']==10
    assert all(old_summary['versions'][v]['occluded_shown']==3 for v in FIELDS)
    assert new_summary==submitted['new_source']['summary']
    inputs={p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    dest.mkdir();write(dest/'adjudication.json',decision)
    write(dest/'reference-snapshot.json',dict(status='ADJUDICATED',created_utc=now(),rows=all_rows,old_unique_targets=142,new_source_unique_targets=36,total_unique_targets=178,
        unresolved_conflicts=[],history=history,scope='Human reference update only. Keep old and new-source evaluation strata separate.',
        reviewer_qualification_verified=False,inputs_sha256=inputs))
    report=dict(status='ADJUDICATED',evaluated_utc=now(),old_142_summary=old_summary,new_source_36_summary=new_summary,
        old_142_explicit_errors={v:old_summary['versions'][v]['visible_hidden']+old_summary['versions'][v]['occluded_shown'] for v in FIELDS},
        old_142_relative_gains=sum(r['outcome']['v7_4']=='visible_hidden' and r['outcome']['v7_5_1']=='visible_shown' for r in rows),
        corrections=history,unresolved_conflicts=[],policy_changed=False,coordinates_changed=False,production_promoted=False,
        note='Changed counts reflect corrected labels, not a change in model performance. Sparse samples cannot determine exact recovery timing.')
    write(dest/'evaluation.json',report)
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>78–79 帧标注确认后的评估</title>
<style>body{max-width:980px;margin:32px auto;padding:0 20px;font:16px/1.8 system-ui;color:#26343a}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #bbb;text-align:left}a{color:#176386}</style>
<h1>第 78、79 帧左肩：已确认更正为可见</h1><p>根据用户对“是否正式以本次可见为准”的明确回复“是的”，这两帧的有效标签已改为可见。此前遮挡标注、原评估及本次点击坐标均保留，冲突已解决。76、77 帧采用状态一致的本次复核坐标。</p>
<p>当前结论：76 帧正确显示；77、78、79 帧均为可见却隐藏。此前“78–79 帧隐藏正确”的结论已被本次确认取代。模型规则和坐标没有变化。</p>
<h2>旧两段视频的 142 个不重复标注</h2><p>修订后：67 可见、59 遮挡、16 不确定。不确定点不判对错。</p><table><tr><th>版本</th><th>可见却隐藏</th><th>遮挡却显示</th><th>明确错误总数</th></tr><tr><td>V7.4</td><td>12</td><td>3</td><td>15</td></tr><tr><td>V7.5.1</td><td>10</td><td>3</td><td>13</td></tr></table>
<p>相对改善仍是第 64、65 帧的 2 个点；错误数增加来自参考标签修订，不是模型退化。</p>
<h2>新来源的 36 个标注保持不变</h2><p>两版仍均为 10 个可见却隐藏、1 个遮挡却显示；2 个不确定点不判对错。新来源与旧开发样本分开统计，不将重复复核帧重复计数。有效参考快照共 178 个唯一关节点帧。</p>
<h2>待处理的问题</h2><p>优先检查新视频正面第 75 帧左肘的遮挡误显示，再处理有图像证据支持的误隐藏，以及旧视频 77–79 帧左肩。修订后的 78、79 帧不能继续作为“必须隐藏”的负例；这也不代表应无条件放开退出边界，仍需相邻帧及新来源验证。尚未接入默认工作台。</p>
<p><a href="adjudication.json">用户确认记录</a> · <a href="reference-snapshot.json">修订后的完整参考快照</a> · <a href="evaluation.json">重新统计结果</a> · <a href="../index.html">此前逐帧对照与视频（冲突提示已由本页确认取代）</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    for p,h in inputs.items():assert digest(ROOT/p)==h,p
    write(dest/'receipt.json',dict(assets={p.relative_to(dest).as_posix():digest(p) for p in dest.iterdir() if p.is_file()}))
    pointer=base/'current-human-reference.json';assert not pointer.exists()
    write(pointer,dict(status='ADJUDICATED',snapshot=(dest/'reference-snapshot.json').relative_to(ROOT).as_posix(),snapshot_sha256=digest(dest/'reference-snapshot.json'),
        evaluation=(dest/'evaluation.json').relative_to(ROOT).as_posix(),report=(dest/'index.html').relative_to(ROOT).as_posix(),
        adjudication=(dest/'adjudication.json').relative_to(ROOT).as_posix(),unresolved_conflicts=[],note='Use this snapshot for subsequent experiments; historical reports remain frozen.'))
    print(dest/'index.html');print(report['old_142_explicit_errors']);print('PASS: 178 unique references; 2 status corrections; historical inputs unchanged.')


if __name__=='__main__':main()
