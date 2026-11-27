"""Shared inference for the application and controlled video experiments."""
import cv2
import mediapipe as mp


def largest_pose(poses):
    """Research multi-pose mode: largest projected torso, not persistent identity."""
    return max(poses, key=lambda p: (p[11].x+p[12].x-p[23].x-p[24].x)**2 +
               (p[11].y+p[12].y-p[23].y-p[24].y)**2)


def infer_video(source, video, clip, roi, model, mode='VIDEO', progress=None, max_poses=1):
    if mode not in ('VIDEO', 'IMAGE'):
        raise ValueError('Unsupported inference mode')
    if max_poses not in (1, 2):
        raise ValueError('Unsupported research pose count')
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError('无法打开视频，请重新导入。')
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=getattr(mp.tasks.vision.RunningMode, mode), num_poses=max_poses,
        min_pose_detection_confidence=.5, min_pose_presence_confidence=.5,
        min_tracking_confidence=.5)
    frames, last_ms, last_t = [], -1, -1.0
    frame_index, next_sample = 0, clip['start']
    sample_hz = min(60.0, video['fps'])
    x0, y0 = int(roi[0] * video['width']), int(roi[1] * video['height'])
    x1, y1 = int(roi[2] * video['width']), int(roi[3] * video['height'])
    try:
        with mp.tasks.vision.PoseLandmarker.create_from_options(options) as detector:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if frame_index and t <= last_t:
                    raise RuntimeError('视频时间戳无法可靠读取，请重新转码后导入。')
                last_t = t
                frame_index += 1
                if t > clip['end'] + .001:
                    break
                if t + .001 < next_sample:
                    continue
                next_sample = t + 1 / sample_hz
                rgb = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
                stamp = max(last_ms + 1, round(t * 1000))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(mp_image, stamp) if mode == 'VIDEO' else detector.detect(mp_image)
                last_ms = stamp
                landmarks = None
                if result.pose_landmarks:
                    pose = result.pose_landmarks[0] if max_poses == 1 else largest_pose(result.pose_landmarks)
                    landmarks = [[round((p.x * (x1 - x0) + x0) / video['width'], 5),
                                  round((p.y * (y1 - y0) + y0) / video['height'], 5),
                                  round(p.z, 5), round(min(p.visibility or 0, p.presence or 0), 4)]
                                 for p in pose]
                frames.append({'t': round(t, 5), 'landmarks': landmarks})
                if progress and len(frames) % 12 == 0:
                    progress(min(.98, (t - clip['start']) / (clip['end'] - clip['start'])))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError('所选片段中没有可解码的帧，请调整片段范围。')
    return frames, sample_hz
