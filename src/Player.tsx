import { useEffect, useRef, useState, type RefObject, type PointerEvent } from 'react'
import { Video, Upload, ScanLine } from 'lucide-react'
import type { PoseFrame, VideoInfo } from './types'
import { nearestFrame } from './poseQuality'

const CONNECTIONS = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [29, 31], [28, 30], [30, 32]]

type Props = {
  videoRef: RefObject<HTMLVideoElement | null>; src?: string; info?: VideoInfo;
  frames?: PoseFrame[]; time: number; skeleton?: boolean; roi?: number[];
  selecting?: boolean; onRoi?: (roi: number[]) => void;
  onTime?: (time: number) => void; onPlaying?: (playing: boolean) => void;
  onUpload: () => void; reference?: boolean; hand?: string
  diagnostic?: boolean; humanPoint?: number[]; unavailableMessage?: string;
}

export default function Player(props: Props) {
  const { videoRef, src, info, frames = [], time, skeleton, roi, selecting, onRoi, onTime, onPlaying, onUpload, reference, hand, diagnostic, humanPoint, unavailableMessage } = props
  const canvas = useRef<HTMLCanvasElement>(null)
  const shell = useRef<HTMLDivElement>(null)
  const origin = useRef<number[] | null>(null)
  const [draft, setDraft] = useState<number[] | null>(null)
  const [videoError, setVideoError] = useState(false)
  const [seeking, setSeeking] = useState(false)
  useEffect(() => setVideoError(false), [src])

  useEffect(() => {
    const el = videoRef.current
    if (!el || !onTime) return
    if (diagnostic && 'requestVideoFrameCallback' in el) {
      let callback = 0
      const tick = (_now: number, metadata: VideoFrameCallbackMetadata) => {
        onTime(metadata.mediaTime)
        callback = el.requestVideoFrameCallback(tick)
      }
      callback = el.requestVideoFrameCallback(tick)
      return () => el.cancelVideoFrameCallback(callback)
    }
    let frame = 0
    const tick = () => { if (!el.paused) onTime(el.currentTime); frame = requestAnimationFrame(tick) }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [src, onTime, videoRef, diagnostic])

  useEffect(() => {
    const c = canvas.current, container = shell.current
    if (!c || !container || !info) return
    const draw = () => {
      const { width, height } = container.getBoundingClientRect()
      const dpr = window.devicePixelRatio || 1
      c.width = width * dpr; c.height = height * dpr
      const ctx = c.getContext('2d')!
      ctx.scale(dpr, dpr)
      const scale = Math.min(width / info.width, height / info.height)
      const w = info.width * scale, h = info.height * scale, x = (width - w) / 2, y = (height - h) / 2
      const point = (p: number[]) => [x + p[0] * w, y + p[1] * h]
      if (skeleton) {
        ctx.save(); ctx.beginPath(); ctx.rect(x, y, w, h); ctx.clip()
        const f = nearestFrame(frames, time)
        if (f?.landmarks) {
          const p = f.landmarks
          ctx.lineWidth = 2.5; ctx.lineCap = 'round'
          for (const [a, b] of CONNECTIONS) {
            if (![p[a], p[b]].every(q => q?.slice(0, 2).every(Number.isFinite))) continue
            const low = p[a][3] < .6 || p[b][3] < .6
            if (low && !diagnostic) continue
            ctx.setLineDash(low ? [4, 4] : [])
            const start = point(p[a]), end = point(p[b])
            ctx.strokeStyle = (hand === 'left' ? [11, 13] : [12, 14]).includes(a) ? '#f3bd59' : '#59c9ee'
            ctx.beginPath(); ctx.moveTo(start[0], start[1]); ctx.lineTo(end[0], end[1]); ctx.stroke()
          }
          p.forEach((q, i) => {
            if (i < 11 || !q.slice(0, 2).every(Number.isFinite) || (q[3] < .6 && !diagnostic)) return
            const [px, py] = point(q)
            ctx.setLineDash([])
            ctx.fillStyle = '#ecfff7'; ctx.strokeStyle = '#173f30'; ctx.lineWidth = 1.5
            ctx.beginPath(); ctx.arc(px, py, 3.5, 0, Math.PI * 2); ctx.fill(); ctx.stroke()
          })
        }
        ctx.restore()
      }
      if (humanPoint) {
        const [px, py] = point(humanPoint)
        ctx.save(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([])
        ctx.beginPath(); ctx.moveTo(px - 7, py); ctx.lineTo(px + 7, py); ctx.moveTo(px, py - 7); ctx.lineTo(px, py + 7); ctx.stroke(); ctx.restore()
      }
      const r = draft || roi
      if (r && (selecting || r.some((n, i) => n !== [0, 0, 1, 1][i]))) {
        ctx.strokeStyle = '#ffc767'; ctx.lineWidth = 2; ctx.setLineDash([7, 5])
        ctx.strokeRect(x + r[0] * w, y + r[1] * h, (r[2] - r[0]) * w, (r[3] - r[1]) * h)
      }
    }
    draw()
    const observer = new ResizeObserver(draw); observer.observe(container)
    return () => observer.disconnect()
  }, [info, frames, time, skeleton, roi, selecting, draft, hand, diagnostic, humanPoint])

  const position = (e: PointerEvent) => {
    const r = shell.current!.getBoundingClientRect(), scale = Math.min(r.width / info!.width, r.height / info!.height)
    const w = info!.width * scale, h = info!.height * scale
    return [Math.max(0, Math.min(1, (e.clientX - r.left - (r.width - w) / 2) / w)), Math.max(0, Math.min(1, (e.clientY - r.top - (r.height - h) / 2) / h))]
  }
  const makeRect = (p: number[]) => [Math.min(origin.current![0], p[0]), Math.min(origin.current![1], p[1]), Math.max(origin.current![0], p[0]), Math.max(origin.current![1], p[1])]

  return <div className={`video-shell ${selecting ? 'selecting' : ''}`} ref={shell}>
    {src ? <>
      <video ref={videoRef} src={src} playsInline muted preload="metadata"
        onTimeUpdate={e => { if (!diagnostic || (!e.currentTarget.seeking && !('requestVideoFrameCallback' in e.currentTarget))) onTime?.(e.currentTarget.currentTime) }}
        onSeeking={() => setSeeking(true)}
        onSeeked={e => { setSeeking(false); onTime?.(e.currentTarget.currentTime) }}
        onPlay={() => onPlaying?.(true)} onPause={() => onPlaying?.(false)}
        onEnded={() => onPlaying?.(false)} onError={() => setVideoError(true)} />
      <canvas ref={canvas} className="pose-canvas" style={diagnostic && seeking ? { visibility: 'hidden' } : undefined} />
      {selecting && <div className="selection-layer" onPointerDown={e => { origin.current = position(e); e.currentTarget.setPointerCapture(e.pointerId); setDraft([...origin.current, ...origin.current]) }}
        onPointerMove={e => { if (origin.current) setDraft(makeRect(position(e))) }}
        onPointerUp={e => { if (!origin.current) return; const r = makeRect(position(e)); if (r[2] - r[0] >= .1 && r[3] - r[1] >= .1) onRoi?.(r.map(n => Math.round(n * 10000) / 10000)); origin.current = null; setDraft(null) }}
        onPointerCancel={() => { origin.current = null; setDraft(null) }} />}
      {selecting && <div className="video-hint"><ScanLine size={15} />拖动框选人物的完整活动范围</div>}
      {videoError && <div className="video-hint">视频加载失败，请刷新页面或重新导入。</div>}
      {unavailableMessage && <div className="video-hint">{unavailableMessage}</div>}
      {!unavailableMessage && !reference && skeleton && frames.length > 0 && !nearestFrame(frames, time)?.landmarks && <div className="video-hint">{nearestFrame(frames, time) ? '本帧未检出人体' : '此处无分析帧'}</div>}
    </> : <button className="video-empty" onClick={onUpload}>
      <span className="empty-video-icon">{reference ? <Video size={26} /> : <Upload size={26} />}</span>
      <strong>{reference ? '导入示范视频' : '打开训练视频'}</strong>
      <p>{reference ? '选用同机位视频，对齐后逐帧比较' : '选择一段正手高远球练习，开始复盘'}</p>
      <span className="empty-upload">{reference ? '选择示范' : '选择文件'}</span>
      <small>MP4 / MOV / WebM · 120 秒以内 · 最大 250 MB</small>
    </button>}
  </div>
}
