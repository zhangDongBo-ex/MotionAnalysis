"""Audit side-view elbow confidence and model agreement without tuning production."""
import argparse
from collections import Counter
import itertools
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_independent_validation import read, write, digest, verify_hashes, FREEZE

SOURCE = ROOT/'data/qa/clear-teaching-v1'
OUT = ROOT/'data/qa/side-elbow-diagnosis-v1'
JOINTS = {11: 5, 12: 6, 13: 7, 14: 8, 15: 9, 16: 10}
KEY_FRAMES = [18, 26, 34, 46, 64, 82]


def verify_inputs():
    verify_hashes(read(FREEZE))
    selection, run = read(SOURCE/'selection.json'), read(SOURCE/'run.json')
    assert digest(SOURCE/'selection.json') == run['selection_sha256']
    for spec, summary in zip(selection['clips'], run['clips']):
        assert spec['id'] == summary['id']
        assert digest(ROOT/spec['path']) == spec['sha256']
        for file, expected in summary['artifact_sha256'].items():
            assert digest(SOURCE/'results'/spec['id']/file) == expected
    return selection


def infer():
    import cv2
    import mediapipe as mp
    selection = verify_inputs()
    OUT.mkdir(exist_ok=False)
    spec = selection['clips'][0]
    assert spec['id'] == 'side-arm' and spec['roi'] == [0, 0, 1, 1]
    manifest = dict(selection_sha256=digest(SOURCE/'selection.json'),
                    freeze_sha256=digest(FREEZE), script_sha256=digest(Path(__file__)),
                    inspected_keyframes=KEY_FRAMES, flash_frames=[77, 78],
                    source_sha256=spec['sha256'],
                    hypotheses=['visibility versus presence', 'VIDEO versus IMAGE',
                                'cross-model same-side versus swapped-side agreement',
                                'RTMW original/padded/flipped sensitivity'],
                    status='REGISTERED_BEFORE_DIAGNOSTIC_INFERENCE', human_labels=None)
    write(OUT/'manifest.json', manifest)
    for mode in ('VIDEO', 'IMAGE'):
        options = mp.tasks.vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/pose_landmarker_heavy.task')),
            running_mode=getattr(mp.tasks.vision.RunningMode, mode), num_poses=1,
            min_pose_detection_confidence=.5, min_pose_presence_confidence=.5,
            min_tracking_confidence=.5)
        frames, last_stamp = [], -1
        cap = cv2.VideoCapture(str(ROOT/spec['path']))
        try:
            with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
                for i, t in enumerate(spec['times']):
                    ok, frame = cap.read()
                    assert ok and abs(cap.get(cv2.CAP_PROP_POS_MSEC)/1000-t) < .0001
                    stamp = max(last_stamp+1, round(t*1000))
                    last_stamp = stamp
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    source = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    result = detector.detect_for_video(source, stamp) if mode == 'VIDEO' else detector.detect(source)
                    landmarks = None
                    if result.pose_landmarks:
                        landmarks = [dict(x=p.x, y=p.y, z=p.z, visibility=p.visibility,
                                          presence=p.presence) for p in result.pose_landmarks[0]]
                    frames.append(dict(t=t, landmarks=landmarks))
                    if (i+1) % 24 == 0:
                        print(mode, i+1, '/', len(spec['times']), flush=True)
                assert not cap.read()[0]
        finally:
            cap.release()
        write(OUT/f'mp-{mode.lower()}.json', dict(mode=mode, source_sha256=spec['sha256'],
              model_sha256=digest(ROOT/'models/pose_landmarker_heavy.task'), frames=frames))
    verify_inputs()


def describe(values):
    import numpy as np
    a = np.asarray(values, dtype=float)
    if not len(a):
        return None
    assert np.isfinite(a).all()
    return dict(n=len(a), min=float(a.min()), median=float(np.median(a)),
                p90=float(np.percentile(a, 90)), max=float(a.max()))


def analyze():
    import numpy as np
    selection = verify_inputs()
    manifest = read(OUT/'manifest.json')
    assert manifest['script_sha256'] == digest(Path(__file__))
    assert manifest['selection_sha256'] == digest(SOURCE/'selection.json')
    spec = selection['clips'][0]
    video, image = [read(OUT/f'mp-{mode}.json')['frames'] for mode in ('video', 'image')]
    base = read(SOURCE/'results/side-arm/baseline.json')['frames']
    w, h = spec['video']['width'], spec['video']['height']
    deltas = []
    for b, v in zip(base, video):
        assert b['t'] == v['t']
        assert (b['landmarks'] is None) == (v['landmarks'] is None)
        if b['landmarks']:
            reconstructed = [[round(p['x'], 5), round(p['y'], 5), round(p['z'], 5),
                              round(min(p['visibility'] or 0, p['presence'] or 0), 4)] for p in v['landmarks']]
            deltas.extend(np.abs(np.array(b['landmarks']) - reconstructed).ravel().tolist())
    reproduction = describe(deltas)
    assert reproduction['max'] <= .0001, 'Cannot attribute scores if VIDEO reproduction differs'
    scores = {}
    for mode, frames in [('video', video), ('image', image)]:
        scores[mode] = dict(missing=sum(f['landmarks'] is None for f in frames), joints={})
        for j in JOINTS:
            points = [f['landmarks'][j] for f in frames if f['landmarks']]
            scores[mode]['joints'][str(j)] = dict(
                visibility=describe([p['visibility'] for p in points]),
                presence=describe([p['presence'] for p in points]),
                min_score_pass=sum(min(p['visibility'], p['presence']) >= .6 for p in points),
                visibility_is_min=sum(p['visibility'] <= p['presence'] for p in points))
    rows, clips = [], []
    for spec in selection['clips']:
        folder = SOURCE/'results'/spec['id']
        baseline = read(folder/'baseline.json')['frames']
        backward = read(folder/'backward.json')['frames']
        variants = [read(folder/f'rtmw-{v}.json')['frames'] for v in ('original','padded','flipped')]
        w, h = spec['video']['width'], spec['video']['height']
        cliprows = []
        for i, f in enumerate(baseline):
            assert all(v[i]['t'] == f['t'] for v in variants)
            if f['landmarks'] is None or any(v[i]['keypoints'] is None for v in variants):
                raise ValueError('Explicit missing-data handling needed')
            mp_xy = np.array(f['landmarks'])[:, :2]*[w,h]
            xy = np.array([v[i]['keypoints'] for v in variants])
            distances = {str(j): float(np.linalg.norm(mp_xy[j]-xy[0,k])) for j,k in JOINTS.items()}
            spread = {str(j): max(float(np.linalg.norm(xy[a,k]-xy[b,k]))
                                  for a,b in itertools.combinations(range(3),2)) for j,k in JOINTS.items()}
            identity = {}
            for label,(l,r) in dict(shoulder=(11,12),elbow=(13,14),wrist=(15,16)).items():
                same = np.linalg.norm(mp_xy[l]-xy[0,JOINTS[l]]) + np.linalg.norm(mp_xy[r]-xy[0,JOINTS[r]])
                swap = np.linalg.norm(mp_xy[l]-xy[0,JOINTS[r]]) + np.linalg.norm(mp_xy[r]-xy[0,JOINTS[l]])
                identity[label] = dict(same_px=float(same), swapped_px=float(swap),
                                       swapped_cost_lower=bool(swap < same))
            row = dict(clip=spec['id'], index=i, source_t=spec['source_times'][i],
                       mp_rtmw_distance_px=distances, rtmw_transform_spread_px=spread,
                       cross_model_identity=identity, mp_elbow_score=f['landmarks'][14][3],
                       rtmw_elbow_peak=float(variants[0][i]['scores'][8]),
                       mp_forward_reverse_elbow_px=float(np.linalg.norm(mp_xy[14]-np.array(backward[i]['landmarks'][14][:2])*[w,h])))
            if spec['id'] == 'side-arm':
                row['flash_effect'] = i in manifest['flash_frames']
                row['raw_selected'] = i in KEY_FRAMES
                if image[i]['landmarks']:
                    p = image[i]['landmarks'][14]
                    row['mp_image_elbow_score'] = min(p['visibility'],p['presence'])
                    row['mp_video_image_elbow_px'] = float(np.linalg.norm(mp_xy[14]-np.array([p['x']*w,p['y']*h])))
            cliprows.append(row)
        subsets = {'all':cliprows}
        if spec['id']=='side-arm':
            subsets.update(nonflash=[r for r in cliprows if not r['flash_effect']],
                           selected=[r for r in cliprows if r['raw_selected']])
        stats = {}
        for name, subset in subsets.items():
            stats[name] = dict(n=len(subset),
                mp_rtmw_distance_px={str(j):describe([r['mp_rtmw_distance_px'][str(j)] for r in subset]) for j in JOINTS},
                rtmw_transform_spread_px={str(j):describe([r['rtmw_transform_spread_px'][str(j)] for r in subset]) for j in JOINTS},
                lower_swapped_cost={part:sum(r['cross_model_identity'][part]['swapped_cost_lower'] for r in subset)
                                    for part in ('shoulder','elbow','wrist')},
                video_image_elbow_px=describe([r['mp_video_image_elbow_px'] for r in subset if 'mp_video_image_elbow_px' in r]))
        clips.append(dict(id=spec['id'], stats=stats))
        rows.extend(cliprows)
    write(OUT/'analysis.json', dict(status='DIAGNOSTIC_NOT_GROUND_TRUTH', human_accuracy=None,
          score_notice='MediaPipe visibility/presence and RTMW raw SimCC peaks are different quantities; never compare numeric scales.',
          distance_notice='Distances measure model disagreement, not anatomical error. Identity test is cross-model consistency only.',
          mp_video_reproduction=reproduction, confidence=scores, clips=clips, frames=rows,
          input_sha256={name:digest(OUT/name) for name in ('mp-video.json','mp-image.json','manifest.json')}))
    print('Saved analysis.json; production unchanged', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['infer','analyze'])
    args = p.parse_args()
    infer() if args.command=='infer' else analyze()
