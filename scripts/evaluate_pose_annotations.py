"""Audit model distances to explicitly uncertain visual references, never accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np


def evaluate(annotation, result):
    records = []
    for ref in annotation['frames']:
        f = min(result['frames'], key=lambda x: abs(x['t'] - ref['t']))
        if abs(f['t'] - ref['t']) > .00001:
            raise ValueError('Reference timestamp absent; no nearest-frame borrowing')
        for name, index in annotation['joint_indices'].items():
            p = f['landmarks'][index] if f['landmarks'] else None
            distance = None
            if p and np.isfinite([p[0], p[1], p[3]]).all() and p[3] >= .6:
                xy = np.array(p[:2]) * [annotation['width'], annotation['height']]
                distance = float(np.linalg.norm(xy - ref[name]['xy']))
            records.append({'frame_index': ref['frame_index'], 't': ref['t'], 'split': ref['split'],
                            'groups': ref.get('groups', []),
                            'joint': name, 'distance_px': round(distance, 3) if distance is not None else None,
                            'outside_radius_px': round(max(0, distance - ref[name]['radius_px']), 3) if distance is not None else None,
                            'quality_excluded': f.get('quality', {}).get('excluded', False)})
    summary = {}
    groups = list(dict.fromkeys(['all','development','check','control','fast_window'] +
                  [r['split'] for r in records] + [g for r in records for g in r['groups']]))
    for group in groups:
        summary[group] = {}
        for name in annotation['joint_indices']:
            rows = [r for r in records if r['joint'] == name and (group == 'all' or r['split'] == group or group in r['groups'] or
                    (group == 'fast_window' and 96 <= r['frame_index'] <= 102))]
            valid = [r for r in rows if r['distance_px'] is not None]
            summary[group][name] = {'points': len(rows), 'available': len(valid),
                'mean_distance_px': round(float(np.mean([r['distance_px'] for r in valid])), 2) if valid else None,
                'mean_outside_radius_px': round(float(np.mean([r['outside_radius_px'] for r in valid])), 2) if valid else None}
    return {'reference_status': annotation['review_status'], 'summary': summary, 'points': records}


def render_annotations(source, annotation, output):
    if hashlib.sha256(source.read_bytes()).hexdigest() != annotation['source_sha256']:
        raise ValueError('Annotation source bytes do not match')
    cap = cv2.VideoCapture(str(source)); cells = []
    wanted = {r['frame_index']: r for r in annotation['frames']}
    for i in range(max(wanted) + 1):
        ok, frame = cap.read()
        if not ok: raise ValueError('Source frame missing')
        if i not in wanted: continue
        ref = wanted[i]
        if abs(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 - ref['t']) > .00001:
            raise ValueError('Source timestamp mismatch')
        for name, color in zip(annotation['joint_indices'], [(255,180,60),(60,230,255),(230,100,255)]):
            xy = tuple(ref[name]['xy']); radius = ref[name]['radius_px']
            cv2.circle(frame, xy, radius, color, 1, cv2.LINE_AA)
            cv2.drawMarker(frame, xy, color, cv2.MARKER_CROSS, 9, 1)
            cv2.putText(frame, name[0].upper(), (xy[0]+7,xy[1]-7), 0, .45, color, 1, cv2.LINE_AA)
        crop = frame[380:700,650:1120]
        cell = np.zeros((370,470,3),np.uint8); cell[50:] = crop
        cv2.putText(cell,f'Frame {i} | {ref["t"]:.5f}s | {ref["split"]}',(8,18),0,.45,(245,245,245),1)
        cv2.putText(cell,'Visual estimate + uncertainty; NOT ground truth',(8,40),0,.4,(200,200,220),1)
        cells.append(cell)
    cap.release()
    while len(cells)%3: cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(output),np.vstack([np.hstack(cells[i:i+3]) for i in range(0,len(cells),3)]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('annotation',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--result',nargs=2,action='append',default=[])
    p.add_argument('--video',type=Path)
    args=p.parse_args();a=json.loads(args.annotation.read_text(encoding='utf-8'))
    args.output.mkdir(parents=True,exist_ok=True)
    report={name:evaluate(a,json.loads(Path(path).read_text(encoding='utf-8'))) for name,path in args.result}
    (args.output/'evaluation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.video: render_annotations(args.video,a,args.output/'annotations.jpg')
    for name,r in report.items(): print(name,json.dumps(r['summary']['fast_window']))


if __name__=='__main__': main()
