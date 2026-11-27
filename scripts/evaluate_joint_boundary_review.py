"""Evaluate supplied human boundary annotations without changing labels or policies."""
import argparse
from collections import Counter
from pathlib import Path
import html
import json
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_independent_validation import read,write,digest,now
from scripts.independent_review import validate_labels
from scripts.export_joint_availability_v6 import OUT,SOURCE,V6,CN
from scripts.validate_v5_occlusion import verify

VERSIONS=('v5','v6','v6_1')


def summarize(rows):
    result={}
    for version in VERSIONS:
        counts=Counter(r['human_status']+('_available' if r['available'][version] else '_hidden') for r in rows)
        visible=sum(r['human_status']=='visible' for r in rows)
        occluded=sum(r['human_status']=='occluded' for r in rows)
        uncertain=sum(r['human_status']=='uncertain' for r in rows)
        out=sum(r['human_status']=='out_of_frame' for r in rows)
        common=[r['distance_px'][version] for r in rows if r['human_status']=='visible' and all(r['available'].values()) and r['distance_px'][version] is not None]
        raw=[r['distance_px'][version] for r in rows if r['human_status']=='visible' and r['distance_px'][version] is not None]
        result[version]=dict(counts=dict(counts),visible_n=visible,occluded_n=occluded,uncertain_n=uncertain,out_of_frame_n=out,
            visible_hidden_n=counts['visible_hidden'],occluded_available_n=counts['occluded_available'],
            visible_hidden_fraction=counts['visible_hidden']/visible if visible else None,
            occluded_available_fraction=counts['occluded_available']/occluded if occluded else None,
            uncertain_available_n=counts['uncertain_available'],
            binary_accuracy_on_visible_or_occluded=(counts['visible_available']+counts['occluded_hidden'])/(visible+occluded) if visible+occluded else None,
            common_visible_coordinate_n=len(common),common_visible_mean_distance_px=float(np.mean(common)) if common else None,
            all_visible_archived_coordinate_n=len(raw),all_visible_archived_mean_distance_px=float(np.mean(raw)) if raw else None)
    return result


def main(path):
    verify();packet=OUT/'boundary-human-review'
    for base in [OUT,V6,packet]:
        for name,sha in read(base/'receipt.json')['assets'].items():assert digest(base/name)==sha,name
    for name,sha in read(V6/'manifest.json')['input_sha256'].items():assert digest(ROOT/name)==sha
    for name,sha in read(OUT/'manifest.json')['code_sha256'].items():assert digest(ROOT/name)==sha
    labels=read(path);template=read(packet/'labels-template.json');validate_labels(labels,template)
    source_sha=digest(path);dest=OUT/('human-evaluation-'+source_sha[:12]+'-'+digest(Path(__file__))[:6]);dest.mkdir(exist_ok=False)
    (dest/'human-review.json').write_bytes(path.read_bytes())
    assert digest(dest/'human-review.json')==source_sha
    models={}
    for clip in {f['clip_id'] for f in labels['frames']}:
        models[clip]={'v5':read(SOURCE/'comparison'/clip/'v5.json')['frames'],
            'v6':read(V6/clip/'frames.json')['frames'],'v6_1':read(OUT/clip/'frames.json')['frames']}
    rows=[]
    for ref in labels['frames']:
        i=ref['frame_index'];clip=ref['clip_id'];frames={k:m[i] for k,m in models[clip].items()}
        assert all(f['t']==ref['t'] for f in frames.values())
        assert frames['v5']['landmarks']==frames['v6']['landmarks']==frames['v6_1']['landmarks']
        for j,h in ref['joints'].items():
            available={'v5':bool(frames['v5']['landmarks']) and frames['v5']['offline_elbow_segment_v5']['review_valid'],
                'v6':frames['v6']['joint_availability_v6'][j]['review_available'],
                'v6_1':frames['v6_1']['joint_review_v6_1'][j]['review_available']}
            distances={}
            for version,f in frames.items():
                distances[version]=float(np.linalg.norm(np.array(f['landmarks'][int(j)][:2])*[ref['width'],ref['height']]-h['xy'])) if h['status']=='visible' and f['landmarks'] else None
            row=dict(clip_id=clip,index=i,t=ref['t'],joint=int(j),joint_name=CN[int(j)],human_status=h['status'],human_xy=h['xy'],
                available=available,distance_px=distances,reasons=frames['v6_1']['joint_review_v6_1'][j]['reasons'],
                checks=frames['v6_1']['joint_review_v6_1'][j]['checks'],raw_image='../boundary-human-review/'+ref['image'])
            row['finding']='occluded_but_available' if h['status']=='occluded' and available['v6_1'] else 'visible_but_hidden' if h['status']=='visible' and not available['v6_1'] else 'uncertain_reference' if h['status']=='uncertain' else 'consistent'
            rows.append(row)
    assert len(rows)==108
    summary=summarize(rows)
    assert summary['v6_1']['visible_n']+summary['v6_1']['occluded_n']+summary['v6_1']['uncertain_n']+summary['v6_1']['out_of_frame_n']==len(rows)
    by_joint={str(j):summarize([r for r in rows if r['joint']==j]) for j in CN}
    by_clip={clip:summarize([r for r in rows if r['clip_id']==clip]) for clip in models}
    changed=[r for r in rows if r['available']['v6']!=r['available']['v6_1']]
    result=dict(status='HUMAN_BOUNDARY_EVALUATED_NOT_READY_FOR_DEFAULT',evaluated_utc=now(),
        human_review_sha256=source_sha,template_sha256=digest(packet/'labels-template.json'),evaluator_sha256=digest(Path(__file__)),
        reviewer=labels['reviewer'],scope='18 post-model-selected development frames, one general human reviewer; not population accuracy or coach certification.',
        semantics='V5 availability means legacy display eligibility, not a dedicated visibility classifier. Uncertain references excluded from binary visibility rates.',
        total_joint_reviews=len(rows),summary=summary,by_joint=by_joint,by_clip=by_clip,rows=rows,
        offline_short_run_filter_changes=changed,coordinates_unchanged=True,production_promoted=False,
        decision='Do not promote; fix hidden-yet-supported joints and overly conservative hiding, then validate with labels held fixed.',
        caveats=['Not enough annotations to establish exact visibility transition times between sampled frames.','Human visible does not imply model localization is correct.','Mixed per-joint coverage must not be reported as improved coordinate accuracy.','Supplied uncertain annotations are unknown, not negative labels.'])
    write(dest/'evaluation.json',result)
    def table_row(r):
        s=r['human_status'];a=r['available']['v6_1']
        labels_cn={'visible':'可见','occluded':'遮挡','uncertain':'不确定','out_of_frame':'出画'}
        dist='—' if r['distance_px']['v6_1'] is None else f"{r['distance_px']['v6_1']:.1f}"
        return f'<tr><td>{html.escape(r["clip_id"])}</td><td><a href="{html.escape(r["raw_image"])}">{r["index"]}</a></td><td>{r["joint_name"]}</td><td>{labels_cn[s]}</td><td>{"可用" if a else "隐藏"}</td><td>{dist}</td><td>{html.escape(", ".join(r["reasons"]) or "所有当前规则通过")}</td></tr>'
    sums=''.join(f'<tr><td>{k}</td><td>{v["occluded_available_n"]}/{v["occluded_n"]}</td><td>{v["visible_hidden_n"]}/{v["visible_n"]}</td><td>{v["uncertain_available_n"]}/{v["uncertain_n"]}</td></tr>' for k,v in summary.items())
    jointrows=''.join(f'<tr><td>{CN[int(j)]}</td><td>{s["v6_1"]["occluded_available_n"]}/{s["v6_1"]["occluded_n"]}</td><td>{s["v6_1"]["visible_hidden_n"]}/{s["v6_1"]["visible_n"]}</td></tr>' for j,s in by_joint.items())
    mismatch=''.join(table_row(r) for r in rows if r['finding'] in ['occluded_but_available','visible_but_hidden'])
    focus=''.join(table_row(r) for r in rows if r['joint'] in (14,16))
    final=summary['v6_1']
    status_cn={'visible':'可见','occluded':'遮挡','uncertain':'不确定','out_of_frame':'出画'}
    focus_notes=[]
    for r in rows:
        if r['joint'] not in (14,16) or r['finding']=='consistent':continue
        text=f"{r['clip_id']} 第 {r['index']} 帧{r['joint_name']}：人工为{status_cn[r['human_status']]}，V6.1 为{'可用' if r['available']['v6_1'] else '隐藏'}。"
        if r['human_status']=='uncertain':text+='不能据此确认恢复正确或计入二分类错误。'
        focus_notes.append('<li>'+html.escape(text)+'</li>')
    filter_notes=[]
    for r in changed:
        text=f"{r['clip_id']} 第 {r['index']} 帧{r['joint_name']}：短段过滤后由可用转为隐藏，人工为{status_cn[r['human_status']]}。"
        filter_notes.append('<li>'+html.escape(text)+'</li>')
    mismatch_n=sum(r['finding'] in ['occluded_but_available','visible_but_hidden'] for r in rows)
    shoulder_missed=by_joint['11']['v6_1']['occluded_available_n']
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>18 帧人工边界复核结果</title>
<style>body{{max-width:1400px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}.note{{background:white;padding:16px;border-left:4px solid #b16f3d}}table{{border-collapse:collapse;width:100%}}td,th{{padding:8px;border:1px solid #bbc5ca;text-align:left}}td{{overflow-wrap:anywhere}}a{{color:#135f7a}}details{{margin:24px 0}}</style>
<h1>人工边界复核：V6.1 暂不接入默认分析</h1><p class="note">{len(labels['frames'])} 帧、{len(rows)} 个关节均通过身份与完整性校验：{final['visible_n']} 个可见、{final['occluded_n']} 个遮挡、{final['uncertain_n']} 个不确定、{final['out_of_frame_n']} 个出画。依据本次标注，V6.1 隐藏了 {final['counts'].get('occluded_hidden',0)} 个遮挡点，但仍开放 {final['occluded_available_n']} 个；同时隐藏了 {final['visible_hidden_n']} 个可见点。</p>
<p>这是模型运行后挑选的边界样本，由一位普通人工标注者复核。以下分母只对应这些样本；不代表整段视频、人群准确率或教练认证。不确定点不参与二分类正确率。</p>
<h2>版本比较</h2><table><tr><th>版本</th><th>遮挡却可用 / 人工遮挡</th><th>可见却隐藏 / 人工可见</th><th>人工不确定但可用 / 不确定</th></tr>{sums}</table>
<p>V5 表示旧版显示资格，不是专门的可见性分类器。三个版本坐标完全相同；只改变可用性，不能宣称定位精度提升。</p>
<h2>按关节定位问题</h2><table><tr><th>关节</th><th>遮挡却可用</th><th>可见却隐藏</th></tr>{jointrows}</table>
<p>{final['occluded_available_n']} 个遮挡却可用的点中，{shoulder_missed} 个是左肩。当前肩部没有独立的投影遮挡风险检查；置信度与模型一致性不等于真实可见。</p>
<h2>重点边界</h2><ul>{''.join(focus_notes)}</ul>
<h2>短段过滤的代价</h2><ul>{''.join(filter_notes)}</ul><p>人工不确定的点不能计为已证实的准确率改善。</p>
<details open><summary>{mismatch_n} 个明确冲突点（点击帧号查看原图）</summary><table><tr><th>视频</th><th>帧</th><th>关节</th><th>人工</th><th>V6.1</th><th>可见点距离 px</th><th>规则原因</th></tr>{mismatch}</table></details>
<details><summary>全部持拍侧肘腕边界（包含不确定）</summary><table><tr><th>视频</th><th>帧</th><th>关节</th><th>人工</th><th>V6.1</th><th>可见点距离 px</th><th>规则原因</th></tr>{focus}</table></details>
<p>下一步优先处理远侧肩部与躯干遮挡证据，再分别处理过早恢复和误隐藏；保留本次人工答案，不能将它们改成符合模型的结果。</p>
<p><a href="evaluation.json">完整评估数据</a> · <a href="human-review.json">原始人工标注存档</a> · <a href="../preview/index.html">此前对比视频</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    write(dest/'receipt.json',dict(assets={p.name:digest(p) for p in dest.iterdir() if p.is_file()}))
    assert digest(path)==source_sha
    print(dest)
    print(json.dumps({k:dict(occluded_available=v['occluded_available_n'],visible_hidden=v['visible_hidden_n'],uncertain_available=v['uncertain_available_n'],common_visible_n=v['common_visible_coordinate_n'],common_visible_mean_px=v['common_visible_mean_distance_px']) for k,v in summary.items()},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('labels',type=Path);main(p.parse_args().labels)
