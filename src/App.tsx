import { useCallback, useEffect, useRef, useState } from 'react'
import Workbench from './Workbench'
import ExperimentWorkbench from './ExperimentWorkbench'
import { moveMark, referenceTime } from './review'
import { mediaUrl, request, sameAnalysis, timeLabel, type Clip, type Job, type Result, type Session } from './types'

export default function App() {
  const [sessions, setSessions] = useState<Session[]>([])
  const [session, setSession] = useState<Session | null>(null)
  const [result, setResult] = useState<Result | null>(null)
  const [job, setJob] = useState<Job | null>(null)
  const [time, setTime] = useState(0)
  const [refTime, setRefTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(0.5)
  const [skeleton, setSkeleton] = useState(true)
  const [sync, setSync] = useState(true)
  const [loop, setLoop] = useState(true)
  const [selecting, setSelecting] = useState(false)
  const [guide, setGuide] = useState(false)
  const [busy, setBusy] = useState('')
  const [error, setError] = useState('')
  const [toast, setToast] = useState('')
  const [health, setHealth] = useState<{ model_ready: boolean; heavy_model_ready?: boolean; ffmpeg_ready: boolean } | null>(null)
  const [dirty, setDirty] = useState(false)
  const [experimentOpen, setExperimentOpen] = useState(false)
  const trainInput = useRef<HTMLInputElement>(null), refInput = useRef<HTMLInputElement>(null)
  const video = useRef<HTMLVideoElement>(null), reference = useRef<HTMLVideoElement>(null)
  const sessionId = useRef<string | null>(null)
  const active = job?.status === 'queued' || job?.status === 'running'
  const validResult = session && result && sameAnalysis(session, result) ? result : null

  useEffect(() => {
    request<Session[]>('/sessions').then(setSessions).catch(e => setError(`无法连接分析服务：${e.message}`))
    request<{ model_ready: boolean; ffmpeg_ready: boolean }>('/health').then(setHealth).catch(() => setHealth(null))
  }, [])
  useEffect(() => { if (!toast) return; const timer = setTimeout(() => setToast(''), 3500); return () => clearTimeout(timer) }, [toast])
  useEffect(() => {
    const warn = (e: BeforeUnloadEvent) => { if (dirty) { e.preventDefault(); e.returnValue = '' } }
    window.addEventListener('beforeunload', warn); return () => window.removeEventListener('beforeunload', warn)
  }, [dirty])

  const loadSession = async (next: Session) => {
    if (dirty && !window.confirm('当前片段设置或笔记尚未保存，确认切换？')) return
    video.current?.pause(); reference.current?.pause()
    sessionId.current = next.id
    setSession(next); setDirty(false); setResult(null); setJob(null); setTime(0); setRefTime(0); setError(''); setSelecting(false)
    if (next.last_job) {
      try {
        const state = await request<Job>(`/jobs/${next.last_job}`)
        if (sessionId.current !== next.id) return
        setJob(state)
        if (state.status === 'completed') {
          const data = await request<Result>(`/sessions/${next.id}/result`)
          if (sessionId.current === next.id) setResult(data)
        }
      } catch (e) { setError((e as Error).message) }
    }
  }

  useEffect(() => {
    if (!active || !session || !job) return
    let disposed = false, timer: ReturnType<typeof setTimeout>
    const id = session.id, jobId = job.id
    const poll = async () => {
      try {
        const state = await request<Job>(`/jobs/${jobId}`)
        if (disposed) return
        if (state.status === 'completed') {
          const data = await request<Result>(`/sessions/${id}/result`)
          if (!disposed) { setResult(data); setJob(state); setToast('分析完成，可查看骨架与测量指标') }
        } else if (state.status === 'failed') { setJob(state); setError(state.error || '分析失败，请重试。') }
        else { setJob(state); timer = setTimeout(poll, 800) }
      } catch (e) { if (!disposed) { setError((e as Error).message); timer = setTimeout(poll, 2000) } }
    }
    timer = setTimeout(poll, 500)
    return () => { disposed = true; clearTimeout(timer) }
  }, [active, session?.id, job?.id])

  const change = (patch: Partial<Session>) => { setSession(s => s ? { ...s, ...patch } : s); setDirty(true) }
  const upload = async (file: File, isReference = false) => {
    if (!isReference && dirty && !window.confirm('当前修改尚未保存，确认导入新视频？')) return
    setBusy(isReference ? '正在导入示范视频…' : '正在导入并准备视频…'); setError('')
    try {
      const form = new FormData(); form.append('file', file)
      const next = await request<Session>(isReference ? `/sessions/${session!.id}/reference` : '/sessions', { method: 'POST', body: form })
      if (isReference) {
        setSession(s => s ? { ...s, reference: next.reference, reference_anchor: 0 } : next)
        setRefTime(0)
      } else {
        video.current?.pause(); reference.current?.pause(); sessionId.current = next.id
        setSession(next); setResult(null); setJob(null); setTime(0); setRefTime(0); setDirty(false); setSelecting(false)
      }
      setSessions(await request<Session[]>('/sessions'))
      setToast(isReference ? '示范视频已导入，请设置示范关键时刻' : '视频已就绪，请选取一次完整挥拍')
    } catch (e) { setError((e as Error).message) }
    finally { setBusy('') }
  }

  const save = async () => {
    if (!session) return null
    const saved = await request<Session>(`/sessions/${session.id}`, {
      method: 'PATCH', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ clip: session.clip, hand: session.hand, view: session.view, roi: session.roi, pose_model: session.pose_model ?? 'full', reference_anchor: session.reference_anchor, notes: session.notes }),
    })
    setSession(saved); setDirty(false); setSessions(list => list.map(s => s.id === saved.id ? saved : s))
    return saved
  }
  const saveAction = async () => { setBusy('正在保存…'); setError(''); try { await save(); setToast('复盘设置与笔记已保存') } catch (e) { setError((e as Error).message) } finally { setBusy('') } }
  const analyse = async () => {
    setBusy('正在提交分析…'); setError(''); video.current?.pause()
    try {
      const saved = await save()
      if (!saved) return
      const next = await request<Job>(`/sessions/${saved.id}/analyse`, { method: 'POST' })
      setJob(next); setResult(null); setSession(s => s ? { ...s, last_job: next.id } : s)
      setSessions(list => list.map(s => s.id === saved.id ? { ...s, last_job: next.id } : s))
    } catch (e) { setError((e as Error).message) }
    finally { setBusy('') }
  }

  const seek = useCallback((target: number) => {
    if (!video.current) return
    const t = Math.max(0, Math.min(target, video.current.duration || 0))
    video.current.currentTime = t; setTime(t)
  }, [])
  const updateTime = useCallback((t: number) => setTime(t), [])
  const updateRefTime = useCallback((t: number) => setRefTime(t), [])
  const togglePlay = async () => {
    const el = video.current
    if (!el || !session) return
    if (!el.paused) el.pause()
    else {
      if (loop && (el.currentTime < session.clip.start || el.currentTime >= session.clip.end)) seek(session.clip.start)
      el.playbackRate = speed
      try { await el.play() } catch { setError('视频尚未就绪，请稍后重试。') }
    }
  }
  const step = (direction: number) => {
    video.current?.pause()
    // Prefer measured frame timestamps; nominal-frame stepping is the fallback before inference.
    const frames = validResult?.frames || []
    const next = direction > 0 ? frames.find(f => f.t > time + .002) : [...frames].reverse().find(f => f.t < time - .002)
    seek(next?.t ?? time + direction / (session?.video.fps || 30))
  }
  useEffect(() => {
    if (!session) return
    if (video.current) video.current.playbackRate = speed
    if (loop && playing && time >= session.clip.end) { seek(session.clip.start); return }
    const ref = reference.current
    if (!ref || !session.reference || !sync) { ref?.pause(); return }
    const { time: target, within } = referenceTime(time, session.clip.anchor, session.reference_anchor, session.reference.duration)
    if (Number.isFinite(ref.duration) && Math.abs(ref.currentTime - target) > (playing ? .1 : .005)) ref.currentTime = target
    ref.playbackRate = speed
    if (playing && within) { if (ref.paused) void ref.play().catch(() => {}) } else ref.pause()
  }, [time, speed, playing, loop, sync, session?.clip, session?.reference_anchor, session?.reference, seek])

  const mark = (kind: keyof Clip) => {
    if (!session) return
    const clip = moveMark(session.clip, kind, time, session.video.duration)
    setError(''); change({ clip })
  }
  const exportReport = () => {
    if (!session) return
    const blob = new Blob([JSON.stringify({ exported_at: new Date().toISOString(), session, analysis: validResult, notice: '仅包含画面平面测量；不构成动作规范评分。' }, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob), a = document.createElement('a')
    a.href = url; a.download = `motion-review-${session.id.slice(0, 8)}.json`; a.click(); setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  useEffect(() => {
    const handleKey = (event: KeyboardEvent) => {
      if (experimentOpen) return
      if (guide) { if (event.key === 'Escape') setGuide(false); return }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 's') {
        event.preventDefault(); if (session && !busy) void saveAction(); return
      }
      if ((event.target as HTMLElement)?.closest('input, textarea, select, button, [contenteditable="true"]') || event.ctrlKey || event.metaKey || event.altKey || !session) return
      if (event.code === 'Space') { event.preventDefault(); void togglePlay() }
      else if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') { event.preventDefault(); step(event.key === 'ArrowLeft' ? -1 : 1) }
      else if (event.key.toLowerCase() === 'b') setSkeleton(v => !v)
      else if (!active && !busy) {
        const key = ({ i: 'start', o: 'end', m: 'anchor' } as const)[event.key.toLowerCase() as 'i' | 'o' | 'm']
        if (key) { event.preventDefault(); mark(key) }
      }
    }
    window.addEventListener('keydown', handleKey)
    return () => window.removeEventListener('keydown', handleKey)
  })

  return <>{experimentOpen && <ExperimentWorkbench onClose={() => setExperimentOpen(false)} />}
  <div hidden={experimentOpen}><Workbench
    state={{ sessions, session, result, validResult, job, active, time, refTime, playing, speed, skeleton, sync, loop, selecting, guide, busy, error, toast, dirty, health }}
    refs={{ trainInput, refInput, video, reference }}
    actions={{ openExperiment: () => { video.current?.pause(); reference.current?.pause(); setPlaying(false); setExperimentOpen(true) }, loadSession, upload, change, saveAction, analyse, seek, updateTime, updateRefTime, togglePlay, step, mark, exportReport, setSpeed, setSkeleton, setSync, setLoop, setSelecting, setGuide, setError, setToast, setPlaying }}
  /></div></>
}
