import asyncio
import json
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import uuid4

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
from starlette.concurrency import run_in_threadpool

from . import store
from .experiment_preview import router as experiment_router
from .arm_validation import router as arm_validation_router

pool = None
write_lock = asyncio.Lock()
MAX_UPLOAD = 250 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    global pool
    store.init()
    with store.connection() as db:
        db.execute("UPDATE jobs SET status='failed', error='服务已重启，请重新分析。' WHERE status IN ('queued','running')")
    pool = ProcessPoolExecutor(max_workers=1)
    yield
    pool.shutdown(wait=True, cancel_futures=True)


app = FastAPI(title='MotionAnalysis', lifespan=lifespan)
app.include_router(experiment_router)
app.include_router(arm_validation_router)


class Clip(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(gt=0, allow_inf_nan=False)
    anchor: float = Field(ge=0, allow_inf_nan=False)

    @model_validator(mode='after')
    def valid_window(self):
        if not self.start <= self.anchor <= self.end or not .25 <= self.end - self.start <= 15:
            raise ValueError('片段需为 0.25～15 秒，且关键时刻必须在片段内。')
        return self


class Edit(BaseModel):
    clip: Clip
    pose_model: Literal['full', 'heavy'] = 'full'
    hand: Literal['right', 'left'] = 'right'
    view: Literal['side', 'rear', 'other'] = 'side'
    roi: list[float] = Field(default_factory=lambda: [0, 0, 1, 1], min_length=4, max_length=4)
    reference_anchor: float = Field(default=0, ge=0, allow_inf_nan=False)
    notes: str = Field(default='', max_length=4000)

    @model_validator(mode='after')
    def valid_roi(self):
        x0, y0, x1, y1 = self.roi
        if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1 and x1 - x0 >= .1 and y1 - y0 >= .1):
            raise ValueError('人物区域需要位于画面内，宽高至少为画面的 10%。')
        return self


def require_session(session_id):
    session = store.session_by_id(session_id)
    if not session:
        raise HTTPException(404, '复盘记录不存在。')
    return session


@app.get('/api/health')
def health():
    return {'status': 'ok', 'model_ready': (store.MODELS / 'pose_landmarker_full.task').exists(),
            'heavy_model_ready': (store.MODELS / 'pose_landmarker_heavy.task').exists(), 'ffmpeg_ready': bool(shutil.which('ffmpeg'))}


@app.get('/api/sessions')
def list_sessions():
    return store.sessions()


@app.get('/api/sessions/{session_id}')
def get_session(session_id: str):
    return require_session(session_id)


async def persist_upload(file, directory, kind):
    if Path(file.filename or '').suffix.lower() not in {'.mp4', '.mov', '.m4v', '.webm', '.avi', '.mkv'}:
        raise HTTPException(400, '请选择 MP4、MOV、WebM、AVI 或 MKV 视频。')
    directory.mkdir(parents=True, exist_ok=True)
    upload = directory / f'{kind}-source{Path(file.filename).suffix.lower()}'
    count = 0
    try:
        with upload.open('wb') as target:
            while chunk := await file.read(1024 * 1024):
                count += len(chunk)
                if count > MAX_UPLOAD:
                    raise HTTPException(413, '视频不能超过 250 MB。')
                target.write(chunk)
        return await run_in_threadpool(normalize_video, upload, directory / f'{kind}.mp4', file.filename)
    except Exception:
        upload.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


def normalize_video(source, destination, name):
    ffmpeg, ffprobe = shutil.which('ffmpeg'), shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:
        raise HTTPException(503, '请先安装 FFmpeg，并确保 ffmpeg 与 ffprobe 在 PATH 中。')
    temporary = destination.with_name(destination.stem + '-pending.mp4')
    try:
        probe = subprocess.run([ffprobe, '-v', 'error', '-show_format', '-show_streams', '-of', 'json', str(source)], capture_output=True, text=True, timeout=30)
        if probe.returncode:
            raise HTTPException(400, '视频无法读取，请确认文件完整。')
        info = json.loads(probe.stdout)
        duration = float(info.get('format', {}).get('duration', 0))
        if not .25 <= duration <= 120:
            raise HTTPException(400, '请导入 0.25～120 秒的训练片段。')
        # Browser-compatible preview; keep frame timing rather than converting to a nominal CFR.
        completed = subprocess.run([
            ffmpeg, '-y', '-v', 'error', '-i', str(source), '-map', '0:v:0', '-map', '0:a:0?',
            '-vf', "setpts=PTS-STARTPTS,scale=w='min(1920,iw)':h='min(1080,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
            '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '21', '-pix_fmt', 'yuv420p',
            '-fps_mode', 'passthrough', '-c:a', 'aac', '-af', 'asetpts=PTS-STARTPTS',
            '-movflags', '+faststart', str(temporary),
        ], capture_output=True, timeout=240)
        if completed.returncode:
            raise HTTPException(400, '视频转码失败，请使用手机导出的标准 MP4 文件。')
        cap = cv2.VideoCapture(str(temporary))
        try:
            width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            ok, _ = cap.read()
        finally:
            cap.release()
        if not ok or not fps or not width:
            raise HTTPException(400, '视频没有有效画面。')
        temporary.replace(destination)
        return {'name': name, 'version': uuid4().hex, 'duration': duration, 'fps': round(fps, 3), 'width': width, 'height': height, 'frame_count': int(count)}
    except subprocess.TimeoutExpired:
        raise HTTPException(400, '视频处理超时，请尝试更短的片段。')
    finally:
        temporary.unlink(missing_ok=True)


@app.post('/api/sessions', status_code=201)
async def create_session(file: UploadFile = File(...)):
    session_id = uuid4().hex
    directory = store.DATA / session_id
    try:
        video = await persist_upload(file, directory, 'video')
    except Exception:
        shutil.rmtree(directory, ignore_errors=True)
        raise
    end = min(video['duration'], 6)
    session = {'id': session_id, 'created': store.now(), 'video': video, 'reference': None,
               'clip': {'start': 0, 'end': end, 'anchor': end / 2}, 'hand': 'right', 'view': 'side',
               'roi': [0, 0, 1, 1], 'pose_model': 'full', 'reference_anchor': 0, 'notes': '', 'last_job': None}
    store.save_session(session)
    return session


@app.post('/api/sessions/{session_id}/reference')
async def upload_reference(session_id: str, file: UploadFile = File(...)):
    require_session(session_id)
    async with write_lock:
        video = await persist_upload(file, store.DATA / session_id, 'reference')
        session = require_session(session_id)
        session['reference'], session['reference_anchor'] = video, 0
        store.save_session(session)
    return session


@app.patch('/api/sessions/{session_id}')
async def edit_session(session_id: str, edit: Edit):
    async with write_lock:
        session = require_session(session_id)
        if edit.clip.end > session['video']['duration'] + .001:
            raise HTTPException(400, '片段超出视频长度。')
        if session['reference'] and edit.reference_anchor > session['reference']['duration']:
            raise HTTPException(400, '示范关键时刻超出视频长度。')
        session.update(edit.model_dump())
        store.save_session(session)
    return session


@app.post('/api/sessions/{session_id}/analyse', status_code=202)
async def analyse(session_id: str):
    from .analysis import run_job
    async with write_lock:
        session = require_session(session_id)
        variant = session.get('pose_model', 'full')
        if not (store.MODELS / f'pose_landmarker_{variant}.task').exists():
            raise HTTPException(503, f'缺少所选姿态模型，请先运行 python scripts/setup_model.py --variant {variant}。')
        if active := store.active_job(session_id):
            return active
        job_id = uuid4().hex
        store.create_job(job_id, session_id)
        session['last_job'] = job_id
        store.save_session(session)
        pool.submit(run_job, session, job_id)
    return store.job_by_id(job_id)


@app.get('/api/jobs/{job_id}')
def job(job_id: str):
    found = store.job_by_id(job_id)
    if not found:
        raise HTTPException(404, '分析任务不存在。')
    return found


@app.get('/api/sessions/{session_id}/result')
def result(session_id: str):
    session = require_session(session_id)
    job = store.job_by_id(session['last_job']) if session['last_job'] else None
    if not job or job['status'] != 'completed':
        raise HTTPException(404, '分析结果尚未就绪。')
    return FileResponse(store.DATA / session_id / f"result-{job['id']}.json", media_type='application/json')


@app.get('/api/sessions/{session_id}/media/{kind}')
def media(session_id: str, kind: Literal['video', 'reference']):
    session = require_session(session_id)
    if kind == 'reference' and not session['reference']:
        raise HTTPException(404, '尚未导入示范视频。')
    return FileResponse(store.DATA / session_id / f'{kind}.mp4', media_type='video/mp4')


if (store.ROOT / 'dist').exists():
    app.mount('/', StaticFiles(directory=store.ROOT / 'dist', html=True), name='frontend')
