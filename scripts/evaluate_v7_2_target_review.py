"""Evaluate submitted 20-target human labels against frozen versions; no tuning."""
from pathlib import Path
from collections import Counter
import argparse
import html
import json
import shutil
import sys
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.build_v7_2_target_review import OUT as PACKET,V72,GROUPS,validate_labels,read,write,digest,now
from scripts.run_joint_availability_v7_2 import FIELDS,CN,metrics,verify_inputs


def verify():
    data=verify_inputs()
    for name in ('receipt.json','export-receipt.json','final-receipt.json'):
        for p,h in read(V72/name)['assets'].items():assert digest(V72/p)==h,p
    for p,h in read(V72/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    for p,h in read(PACKET/'receipt.json')['assets'].items():assert digest(PACKET/p)==h,p
    manifest=read(V72/'target-review-20-manifest.json')
    assert digest(V72/'target-review-20-manifest.json')==read(PACKET/'receipt.json')['selection_manifest_sha256']
    assert digest(ROOT/'scripts/build_v7_2_target_review.py')==manifest['builder_sha256']
    assert digest(ROOT/'scripts/target_joint_review.html')==manifest['ui_sha256']
    assert digest(V72/'evaluation.json')==manifest['v7_2_evaluation_sha256']
    return data


def compare(labels,models):
    rows=[]
    for f in labels['frames']:
        j=f['target_joint'];h=f['joints'][j];p=models[f['clip_id']][f['frame_index']]
        assert p['t']==f['t']
        available={v:p[field][j]['review_available'] for v,field in FIELDS.items()}
        xy=np.array(p['landmarks'][int(j)][:2])*[f['width'],f['height']]
        known=h['status'] in ('visible','occluded');expected=h['status']=='visible'
        rows.append(dict(clip_id=f['clip_id'],index=f['frame_index'],t=f['t'],joint=int(j),joint_name=CN[int(j)],group_id=f['group_id'],
            human_status=h['status'],human_xy=h['xy'],human_uncertainty_px=h['uncertainty_px'],human_note=f.get('note',''),
            available=available,model_xy=xy.tolist(),coordinate_error_px=float(np.linalg.norm(xy-h['xy'])) if expected else None,
            reasons={v:p[field][j]['reasons'] for v,field in FIELDS.items()},
            improvement_vs_v7_1=known and available['v7_1']!=expected and available['v7_2']==expected,
            regression_vs_v7_1=known and available['v7_1']==expected and available['v7_2']!=expected,
            remaining_conflict=known and available['v7_2']!=expected,
            raw_image='../target-human-review-20/'+f['image']))
    return rows


def render(rows,dest):
    cards=[]
    for r in rows:
        crop=(550,150,1250,800) if r['clip_id']=='anazo-self-occlusion' else (200,300,700,780)
        raw=Image.open(dest/r['raw_image']).convert('RGB').crop(crop);scale=min(384/raw.width,400/raw.height)
        raw=raw.resize((round(raw.width*scale),round(raw.height*scale)));offset=(400-raw.width)//2
        def pt(xy):return (offset+(xy[0]-crop[0])*scale,32+(xy[1]-crop[1])*scale)
        card=Image.new('RGB',(1200,500),'#18242d')
        for c,title in enumerate(('Human reference','V7.1 displayed point','V7.2 displayed point')):
            panel=Image.new('RGB',(400,500),'#18242d');panel.paste(raw,(offset,32));d=ImageDraw.Draw(panel)
            d.text((8,8),title,fill='white')
            if r['human_xy']:
                x,y=pt(r['human_xy']);d.line([(x-5,y),(x+5,y)],fill='#ff7fbc',width=2);d.line([(x,y-5),(x,y+5)],fill='#ff7fbc',width=2)
            if c and r['available']['v7_1' if c==1 else 'v7_2']:
                x,y=pt(r['model_xy']);d.ellipse((x-4,y-4,x+4,y+4),outline='#64d1b0',width=2)
            d.text((8,442),f'{r["clip_id"]} #{r["index"]} | joint {r["joint"]}',fill='white')
            d.text((8,465),'Human: '+r['human_status'] if not c else ('Shown' if r['available']['v7_1' if c==1 else 'v7_2'] else 'Hidden'),fill='white')
            card.paste(panel,(400*c,0))
        name=f'{r["clip_id"]}-{r["index"]:03d}-{r["joint"]}.jpg';card.save(dest/'images'/name,quality=95)
        r['comparison_image']='images/'+name;cards.append(card)
    for i in range(0,len(cards),4):
        batch=cards[i:i+4];sheet=Image.new('RGB',(1200,500*len(batch)))
        for n,card in enumerate(batch):sheet.paste(card,(0,500*n))
        sheet.save(dest/'images'/f'contact-{i//4}.jpg',quality=94)


def main(path):
    verify();labels=validate_labels(read(path),read(PACKET/'labels-template.json'));sha=digest(path)
    dest=V72/('target-human-evaluation-'+sha[:12]);dest.mkdir(exist_ok=False);(dest/'images').mkdir()
    shutil.copyfile(path,dest/'human-review.json')
    models={cid:read(V72/cid/'frames.json')['frames'] for cid in {f['clip_id'] for f in labels['frames']}}
    rows=compare(labels,models);assert len(rows)==20
    old=read(V72/'evaluation.json')['rows'];identity=lambda r:(r['clip_id'],r['index'],r['joint'])
    assert not {identity(r) for r in old}&{identity(r) for r in rows}
    combined=old+rows;assert len(combined)==128
    render(rows,dest)
    common=[r for r in rows if r['human_status']=='visible' and all(r['available'].values())]
    result=dict(status='HUMAN_TARGETS_EVALUATED_DEVELOPMENT_ONLY',evaluated_utc=now(),human_review_sha256=sha,
        template_sha256=digest(PACKET/'labels-template.json'),evaluator_sha256=digest(Path(__file__)),reviewer=labels['reviewer'],
        summary=metrics(rows),by_group={g['id']:metrics([r for r in rows if r['group_id']==g['id']]) for g in GROUPS},
        combined_summary=metrics(combined),new_target_count=20,prior_target_count=108,combined_target_count=128,
        improvements_vs_v7_1=sum(r['improvement_vs_v7_1'] for r in rows),regressions_vs_v7_1=sum(r['regression_vs_v7_1'] for r in rows),
        rows=rows,combined_rows=combined,common_visible_coordinate_count=len(common),coordinates_unchanged=True,
        production_promoted=False,policy_changed=False,
        limits=['Model-selected development boundaries, single self-attested general reviewer; no coach certification.',
            'Uncertain references are unknown, not negative labels.',
            'Frame 153 visible does not imply all 154-160 visible; 157 recovery remains unconfirmed.',
            'No new labels for 135 or 144, so preventing release there still lacks direct human confirmation.',
            'Coordinates never changed; different visible subsets cannot demonstrate localization improvement.'])
    write(dest/'evaluation.json',result)
    def summary_table(summary):
        return '<table><tr><th>版本</th><th>遮挡却展示 ↓</th><th>可见却隐藏 ↓</th><th>不确定但展示（不判对错）</th></tr>'+''.join(f'<tr><td>{v}</td><td>{r["occluded_available"]}/{r["occluded_n"]}</td><td>{r["visible_hidden"]}/{r["visible_n"]}</td><td>{r["uncertain_available"]}/{r["uncertain_n"]}</td></tr>' for v,r in summary.items())+'</table>'
    names={'visible':'可见','occluded':'遮挡','uncertain':'不确定','out_of_frame':'出画'}
    details=''.join(f'<tr><td><a href="{r["comparison_image"]}">{r["clip_id"]} / {r["index"]}</a></td><td>{r["joint_name"]}</td><td>{names[r["human_status"]]}</td><td>{"展示" if r["available"]["v7_1"] else "隐藏"} → {"展示" if r["available"]["v7_2"] else "隐藏"}</td><td>{"改善" if r["improvement_vs_v7_1"] else "退化" if r["regression_vs_v7_1"] else "尚不能判断" if r["human_status"]=="uncertain" else "保持"}</td><td>{"—" if r["coordinate_error_px"] is None else str(round(r["coordinate_error_px"],1))+" px"}</td><td>{html.escape(", ".join(r["reasons"]["v7_2"]) or "当前规则通过")}</td></tr>' for r in rows)
    page=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>20 帧人工复核结果</title><style>body{{max-width:1300px;margin:24px auto;padding:0 18px;font:16px/1.8 system-ui;color:#26333a;background:#f1f2f2}}table{{border-collapse:collapse;width:100%}}td,th{{padding:9px;border:1px solid #bbc5ca;text-align:left}}a{{color:#135f7a}}.note{{padding:16px;background:white;border-left:4px solid #b16f3d}}</style>
<h1>20 帧人工复核：肩部部分改善得到确认，肘部仍需处理</h1><p class="note">已校验 20 个指定关节：5 可见、8 遮挡、7 不确定。相对 V7.1，V7.2 在本批新增标注中改善 {result['improvements_vs_v7_1']} 个点、退化 {result['regressions_vs_v7_1']} 个点。原有 108 点不变；没有修改标注或重新调整算法。</p>
<h2>关键结论</h2><ul><li>女教练左肩 50–53 帧人工可见，V7.2 恢复展示得到支持；54 帧人工遮挡，两版都隐藏。这个窗口的显隐边界与本次标注一致。</li><li>男教练左肩 60–63 帧全部人工遮挡。61–62 帧隐藏是改善；63 帧两版仍误展示。</li><li>男教练左肩 78–80 帧全部人工遮挡。V7.2 新展示的 78、79 帧是退化，80 帧仍正确隐藏；不能把整段肩部延长显示视为改善。</li><li>女教练右肘 153 帧人工可见，V7.2 隐藏是新增错误；154–160 帧全部不确定，因此第 157 帧恢复既未被确认正确，也不能计为错误。不能直接将整个恢复区间前移到 153 帧。</li></ul>
<h2>本批 20 点</h2>{summary_table(result['summary'])}<h2>合并原有标注：128 个不重复关节点</h2>{summary_table(result['combined_summary'])}<p>合计 48 可见、61 遮挡、19 不确定。分母仅限所选开发样本；不是整段视频或独立样本准确率。普通复核者 Boris 的自述身份未验证为专业教练，标注原文件按字节保留。</p>
<h2>逐点比较</h2><p>点击帧号查看原图、人工粉色十字和模型绿色圆点。坐标误差是未改变的模型点到人工点的距离，隐藏点也列出以供诊断；本批没有三个版本共同展示的可见点，不能比较不同展示子集的平均误差来宣称定位提升。</p><table><tr><th>视频 / 帧</th><th>关节</th><th>人工</th><th>V7.1 → V7.2</th><th>相对变化</th><th>原坐标距离</th><th>V7.2 原因</th></tr>{details}</table>
<h2>后续处理重点</h2><p>保留女教练肩部 50–54 帧已确认的改善，收紧男教练肩部 63、78–79 帧的错误放行。右肘 153 帧误隐藏与 154–160 帧可见性不确定分别处理，同时保留短片段过滤。135、144 帧不在本包，仍不能称已获人工确认。尚不接入默认工作台。</p><p><a href="evaluation.json">完整评估数据</a> · <a href="human-review.json">原始人工标注存档</a> · <a href="../index.html">先前两段完整视频对比</a></p></html>'''
    (dest/'index.html').write_text(page,encoding='utf-8')
    verify();assert digest(path)==sha==digest(dest/'human-review.json')
    write(dest/'validation.json',dict(status='PASS',sample_identity_verified=True,reviewer_attestation_validated=True,raw_images_verified=True,
        frozen_models_and_prior_reports_unchanged=True,labels_byte_exact=True,new_rows=20,prior_rows=108,duplicate_joint_frames=0,
        uncertain_excluded_from_binary_errors=True))
    write(dest/'receipt.json',dict(assets={str(p.relative_to(dest)):digest(p) for p in dest.rglob('*') if p.is_file()}))
    print(dest/'index.html');print(json.dumps(dict(summary=result['summary'],combined=result['combined_summary'],gains=result['improvements_vs_v7_1'],regressions=result['regressions_vs_v7_1']),ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('labels',type=Path);main(p.parse_args().labels)
