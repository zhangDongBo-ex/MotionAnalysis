import { useEffect, useRef, useState, type PointerEvent } from 'react'
import { Crosshair, Film, Scissors } from 'lucide-react'
import { moveMark } from './review'
import { timeLabel, type Clip } from './types'

type Props = {
  src?: string; duration: number; time: number; clip?: Clip; disabled: boolean;
  onSeek: (t: number) => void; onClip: (clip: Clip) => void;
}

function Filmstrip({ src, duration }: { src?: string; duration: number }) {
  const [images, setImages] = useState<string[]>([])
  useEffect(() => {
    setImages([])
    if (!src || !duration) return
    const video = document.createElement('video')
    video.muted = true; video.preload = 'auto'; video.src = src
    let cancelled = false
    const listeners = new Set<() => void>()
    const wait = (event: string) => new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => { clean(); reject(new Error('thumbnail timeout')) }, 10000)
      const finish = () => { clean(); resolve() }
      const fail = () => { clean(); reject(new Error('thumbnail decode failed')) }
      const clean = () => { clearTimeout(timer); video.removeEventListener(event, finish); video.removeEventListener('error', fail); listeners.delete(fail) }
      listeners.add(fail); video.addEventListener(event, finish, { once: true }); video.addEventListener('error', fail, { once: true })
    })
    void (async () => {
      try {
        if (video.readyState < 2) await wait('loadeddata')
        const canvas = document.createElement('canvas')
        canvas.width = 128; canvas.height = 72
        const context = canvas.getContext('2d')!
        const frames: string[] = []
        for (let i = 0; i < 10 && !cancelled; i++) {
          const ready = wait('seeked')
          video.currentTime = Math.min(duration - .02, (i + .5) / 10 * duration)
          await ready
          if (cancelled) return
          const scale = Math.min(128 / video.videoWidth, 72 / video.videoHeight)
          const w = video.videoWidth * scale, h = video.videoHeight * scale
          context.fillStyle = '#131519'; context.fillRect(0, 0, 128, 72)
          context.drawImage(video, (128 - w) / 2, (72 - h) / 2, w, h)
          frames.push(canvas.toDataURL('image/jpeg', .65))
        }
        if (!cancelled) setImages(frames)
      } catch { /* Missing thumbnails must never block the video or timeline. */ }
    })()
    return () => { cancelled = true; listeners.forEach(cancel => cancel()); video.removeAttribute('src'); video.load() }
  }, [src, duration])
  return <div className="filmstrip" aria-hidden="true">{images.map((image, i) => <img src={image} key={i} alt="" />)}</div>
}

export default function Timeline({ src, duration, time, clip, disabled, onSeek, onClip }: Props) {
  const surface = useRef<HTMLDivElement>(null)
  const [zoom, setZoom] = useState(false)
  const dragging = useRef<'seek' | keyof Clip | null>(null)
  const [dragRange, setDragRange] = useState<{ start: number; end: number } | null>(null)
  const start = dragRange?.start ?? (zoom && clip ? Math.max(0, clip.start - 1) : 0)
  const end = dragRange?.end ?? (zoom && clip ? Math.min(duration, clip.end + 1) : duration || 10)
  const span = Math.max(.25, end - start)
  const percent = (t: number) => Math.max(0, Math.min(100, (t - start) / span * 100))
  const pointerTime = (event: PointerEvent) => {
    const bounds = surface.current!.getBoundingClientRect()
    return Math.max(start, Math.min(end, start + (event.clientX - bounds.left) / bounds.width * span))
  }
  const update = (event: PointerEvent) => {
    const t = pointerTime(event)
    if (dragging.current === 'seek') onSeek(t)
    else if (clip && dragging.current) onClip(moveMark(clip, dragging.current, t, duration))
  }
  const handle = (event: PointerEvent, kind: keyof Clip | 'seek') => {
    if (disabled || !clip) return
    event.preventDefault(); event.stopPropagation()
    dragging.current = kind
    setDragRange({ start, end })
    surface.current!.setPointerCapture(event.pointerId)
    update(event)
  }
  return <section className="timeline" aria-label="动作时间轴">
    <div className="timeline-heading"><h2><Scissors size={15} />片段时间轴</h2><div className="timeline-options"><button disabled={!clip} aria-pressed={zoom} onClick={() => setZoom(z => !z)}>{zoom ? '显示完整视频' : '聚焦所选片段'}</button><span>{clip ? `${(clip.end - clip.start).toFixed(2)} s 已选` : '尚未选段'}</span></div></div>
    <div className="timeline-body"><div className="track-label"><span>V1</span><Film size={14} />训练视频</div>
      <div className="timeline-surface" ref={surface} onPointerDown={e => handle(e, 'seek')}
        onPointerMove={e => { if (dragging.current) update(e) }} onPointerUp={() => { dragging.current = null; setDragRange(null) }} onPointerCancel={() => { dragging.current = null; setDragRange(null) }}>
        <div className="ruler">{Array.from({ length: 7 }, (_, i) => <span key={i} style={{ left: `${i / 6 * 100}%` }}>{timeLabel(start + i / 6 * span)}</span>)}</div>
        <div className="video-track">{!zoom && <Filmstrip src={src} duration={duration} />}{!src && <span className="track-empty">导入视频后，在这里定位和选取动作</span>}
          {clip && <div className="selection-band" style={{ left: `${percent(clip.start)}%`, width: `${percent(clip.end) - percent(clip.start)}%` }}><span>所选挥拍</span></div>}
        </div>
        {clip && <>
          {(['start', 'end'] as const).map(kind => <button key={kind} disabled={disabled} className={`trim-handle ${kind}`} style={{ left: `${percent(clip[kind])}%` }} aria-label={kind === 'start' ? '拖动动作起点' : '拖动动作终点'} title={kind === 'start' ? '拖动动作起点' : '拖动动作终点'}
            onPointerDown={e => handle(e, kind)} onKeyDown={e => { if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); onClip(moveMark(clip, kind, clip[kind] + (e.key === 'ArrowLeft' ? -.1 : .1), duration)) } }} />)}
          <button disabled={disabled} className="anchor-handle" style={{ left: `${percent(clip.anchor)}%` }} title="拖动关键时刻" aria-label="拖动关键时刻" onPointerDown={e => handle(e, 'anchor')}
            onKeyDown={e => { if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); onClip(moveMark(clip, 'anchor', clip.anchor + (e.key === 'ArrowLeft' ? -.1 : .1), duration)) } }}><Crosshair size={12} /></button>
          {time >= start && time <= end && <div className="playhead" style={{ left: `${percent(time)}%` }}><span /></div>}
        </>}
      </div>
    </div>
    <div className="timeline-footer"><span><i className="legend-selection" />分析片段 <i className="legend-anchor" />关键时刻</span><span>拖动边缘选段 · 单击时间轴定位</span></div>
  </section>
}
