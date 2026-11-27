"""Final integrity checks and explicitly non-human visual review notes for V7.3."""
from pathlib import Path
from html.parser import HTMLParser
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.run_joint_availability_v7_3 import OUT,PREVIOUS,HUMAN,verify_inputs,read,write,digest,now,metrics,FIELDS


class LocalLinks(HTMLParser):
    def handle_starttag(self,tag,attrs):
        for key,value in attrs:
            if key in ('src','href'):
                assert value and '://' not in value
                assert (OUT/value).is_file(),value


def main():
    data=verify_inputs()
    for name in ('receipt.json','export-receipt.json'):
        for p,h in read(OUT/name)['assets'].items():assert digest(OUT/p)==h,p
    for p,h in read(OUT/'manifest.json')['input_sha256'].items():assert digest(ROOT/p)==h,p
    assert digest(ROOT/'scripts/export_joint_availability_v7_3.py')==read(OUT/'export-manifest.json')['exporter_sha256']
    assert digest(OUT/'human-review-original.json')==digest(PREVIOUS/'human-review.json')
    assert digest(OUT/'human-review-targets.json')==digest(HUMAN/'human-review.json')
    report=read(OUT/'evaluation.json');assert metrics(report['rows'])==report['summary']
    assert report['gains']==4 and report['regressions']==0
    for r in report['rows']:
        if r['batch']=='original108':assert r['available']['v7_2']==r['available']['v7_3']
    changes=[]
    for s in data['clips']:
        cid=s['id'];before=read(PREVIOUS/cid/'frames.json')['frames'];after=read(OUT/cid/'frames.json')['frames']
        for i,(a,b) in enumerate(zip(before,after)):
            for key,value in a.items():assert b[key]==value,(cid,i,key)
            for j in range(11,17):
                x=a[FIELDS['v7_2']][str(j)]['review_available'];y=b[FIELDS['v7_3']][str(j)]['review_available']
                if x!=y:changes.append((cid,i,j,y))
                if j in (15,16) or (cid=='anazo-self-occlusion' and j in (11,12)):assert x==y
        if cid=='anazo-self-occlusion':
            assert all(not after[i][FIELDS['v7_3']]['14']['review_available'] for i in (135,144,152))
            assert after[153][FIELDS['v7_3']]['14']['review_available']
    expected=[('anazo-self-occlusion',i,14,True) for i in range(153,157)]+[('botong-clear-occlusion',i,11,False) for i in range(63,80)]
    assert sorted(changes)==sorted(expected)
    transitions={v:sum(j['transitions'][v] for c in report['clips'] for j in c['joints'].values()) for v in ('v7_2','v7_3')}
    assert transitions==dict(v7_2=40,v7_3=38)
    LocalLinks().feed((OUT/'index.html').read_text(encoding='utf-8'))
    testnames=['joint_availability_v7_3','joint_availability_v7_2','joint_review_stability_v7_1','joint_availability_v7','joint_availability_v6','joint_review_stability_v6','elbow_segmented_v5','target_review_evaluation','target_joint_review']
    command=[sys.executable,'-m','pytest',*[f'tests/test_{n}.py' for n in testnames],'-q','--tb=short']
    result=subprocess.run(command,cwd=ROOT,text=True,encoding='utf-8',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (OUT/'tests.txt').write_text(result.stdout,encoding='utf-8');assert result.returncode==0,result.stdout
    assert '72 passed' in result.stdout
    write(OUT/'visual-review.json',dict(reviewed_utc=now(),reviewer='AI assistant visual inspection; not new human labels or coach certification',
        method='Viewed exported raw boundary contact sheets and overlay stills; full videos decoded for integrity, not claimed watched in real time.',
        inspected_images=['boundary-preview/anazo-self-occlusion-14-newly_shown-153.jpg','boundary-preview/botong-clear-occlusion-11-newly_hidden-63.jpg',
            'preview/anazo-self-occlusion/frame-153.jpg','preview/anazo-self-occlusion/frame-050.jpg','preview/anazo-self-occlusion/frame-054.jpg',
            'preview/botong-clear-occlusion/frame-063.jpg','preview/botong-clear-occlusion/frame-079.jpg'],
        observations_zh=[
            '女教练 50 帧肩部展示及 54 帧隐藏在两版一致，与已有人工状态一致；全片肩部状态相等另由自动审计确认。',
            '女教练 153 帧右肘在新版恢复，点靠近身体外侧袖部，使用已有人工可见标注判定改善；坐标未动，距人工点约 11.18 像素。',
            '152–157 连续截图中衣袖、躯干和右臂轮廓接近；不能仅凭衣物轮廓替代 154–156 的不确定标签。新增展示仍未得到人工确定性支持。',
            '男教练 63、79 帧的左肩点和相连骨段在新版不再绘制，与已有遮挡标签一致。62–64、78–80 原图窗口均为偏背面姿态，但不能据此认定 64–77 的关节中心全部遮挡。',
            '短展示段为零、切换 40→38 是序列统计；截图检查没有证明动态感知上完全无闪烁。'],
        unresolved=['Male left shoulder 64-77 newly hidden without human labels.','Female right elbow 154-156 newly shown with uncertain human labels.','Exact recovery timing remains unconfirmed.'],labels_changed=False))
    write(OUT/'final-checks.json',dict(status='PASS',checked_utc=now(),tests_passed=72,test_command=command,
        frames=372,human_targets=128,known_targets=109,uncertain_targets=19,confirmed_gains=4,confirmed_regressions=0,
        original_human_files_unchanged=True,all_historical_fields_unchanged=True,coordinates_confidences_timestamps_unchanged=True,
        female_shoulder_masks_unchanged=True,wrist_masks_unchanged=True,changed_joint_frames=changes,
        transitions=transitions,short_display_runs=0,local_report_links_valid=True,production_promoted=False,
        finalizer_sha256=digest(Path(__file__))))
    write(OUT/'final-receipt.json',dict(assets={str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file() and p.name!='final-receipt.json'}))
    print(result.stdout);print('PASS: 372 frames, 128 human targets, 4 confirmed gains, 0 confirmed regressions; frozen inputs unchanged.')


if __name__=='__main__':main()
