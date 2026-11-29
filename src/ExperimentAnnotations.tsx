import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { ArrowLeft, Check, Save } from 'lucide-react'
import { request } from './types'
import type { AnnotationPoint, AnnotationState } from './experiment'

type Props = { onClose: () => void; onCompleted: () => void }
const statusNames = { unreviewed: '待处理', visible: '已定位', occluded: '遮挡', uncertain: '不确定' }

export default function ExperimentAnnotations({ onClose, onCompleted }: Props) {
  const [data, setData] = useState<AnnotationState | null>(null)
  const [index, setIndex] = useState(0)
  const [full, setFull] = useState(false)
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const [dirty, setDirty] = useState(false)
  const [attested, setAttested] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const canvas = useRef<HTMLCanvasElement>(null)
  const frame = data?.frames[index]
  const confirmed = data?.frames.filter(point => point.confirmed).length ?? 0
  const complete = !!data && confirmed === data.frames.length
  const crop = full || !data ? [0, 0, data?.width ?? 480, data?.height ?? 852]
    : [data.width * .29, data.height * .32, data.width * .84, data.height * .68]

  useEffect(() => {
    const controller = new AbortController()
    request<AnnotationState>('/experiments/elbow-v5/annotations', { signal: controller.signal })
      .then(setData).catch(error => { if (!controller.signal.aborted) setError(error.message) })
    return () => controller.abort()
  }, [])

  useEffect(() => {
    setImage(null)
    if (!frame) return
    let cancelled = false
    const next = new Image()
    next.onload = () => { if (!cancelled) setImage(next) }
    next.onerror = () => { if (!cancelled) setError('原图读取失败，请返回实验后重新打开。') }
    next.src = frame.image_url
    return () => { cancelled = true }
  }, [frame?.image_url])

  useEffect(() => {
    const element = canvas.current
    if (!element || !frame) return
    const context = element.getContext('2d')!
    const [x0, y0, x1, y1] = crop
    element.width = Math.round((x1 - x0) * 2)
    element.height = Math.round((y1 - y0) * 2)
    context.scale(2, 2)
    if (!image) return
    context.drawImage(image, x0, y0, x1 - x0, y1 - y0, 0, 0, x1 - x0, y1 - y0)
    if (frame.xy) {
      const [x, y] = [frame.xy[0] - x0, frame.xy[1] - y0]
      context.strokeStyle = '#ffbd64'
      context.lineWidth = 1
      context.beginPath()
      context.moveTo(x - 6, y); context.lineTo(x + 6, y)
      context.moveTo(x, y - 6); context.lineTo(x, y + 6)
      context.stroke()
      context.setLineDash([2, 2])
      context.beginPath(); context.arc(x, y, frame.uncertainty_px ?? 8, 0, Math.PI * 2); context.stroke()
    }
  }, [image, frame, full, data?.width, data?.height])

  useEffect(() => {
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (dirty) { event.preventDefault(); event.returnValue = '' }
    }
    window.addEventListener('beforeunload', beforeUnload)
    return () => window.removeEventListener('beforeunload', beforeUnload)
  }, [dirty])

  const changeFrame = (changes: Partial<AnnotationPoint>) => {
    if (!data || busy) return
    setData({ ...data, frames: data.frames.map((point, position) => position === index
      ? { ...point, ...changes, confirmed: false } : point) })
    setDirty(true); setAttested(false); setMessage('有待保存的修改。')
  }

  const markPoint = (event: MouseEvent<HTMLCanvasElement>) => {
    if (!data || !frame || !image || busy) return
    const bounds = event.currentTarget.getBoundingClientRect()
    const [x0, y0, x1, y1] = crop
    const x = x0 + (event.clientX - bounds.left) / bounds.width * (x1 - x0)
    const y = y0 + (event.clientY - bounds.top) / bounds.height * (y1 - y0)
    changeFrame({ status: 'visible', xy: [
      Math.min(data.width - .1, Math.max(0, Math.round(x * 10) / 10)),
      Math.min(data.height - .1, Math.max(0, Math.round(y * 10) / 10)),
    ], uncertainty_px: frame.uncertainty_px ?? 8 })
  }

  const confirmFrame = () => {
    if (!data || !frame || !image || frame.status === 'unreviewed') return
    setData({ ...data, frames: data.frames.map((point, position) => position === index
      ? { ...point, confirmed: true } : point) })
    setDirty(true); setAttested(false); setMessage('本帧已确认，保存草稿可保留进度。')
    setIndex(Math.min(index + 1, data.frames.length - 1))
  }

  const save = async (complete: boolean) => {
    if (!data || busy) return
    setBusy(true); setError(''); setMessage('')
    try {
      const saved = await request<AnnotationState>('/experiments/elbow-v5/annotations', {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
          source_sha256: data.source_sha256, run_sha256: data.run_sha256, revision: data.revision,
          frames: data.frames, reviewer: data.reviewer, complete, human_attestation: complete && attested,
        }),
      })
      setData(saved); setDirty(false); setMessage(complete ? '人工复核已保存。' : '草稿已保存到本机。')
      if (complete) onCompleted()
    } catch (error) { setError((error as Error).message) }
    finally { setBusy(false) }
  }

  const close = () => {
    if (!dirty || window.confirm('有未保存的修改，确定返回实验吗？')) onClose()
  }

  return <div className="experiment-workbench">
    <header className="app-header">
      <button disabled={busy} onClick={close}><ArrowLeft size={16} />返回实验</button>
      <h1>右肘人工复核</h1><span className="experiment-tag">AI 辅助标注</span>
    </header>
    {error && <div role="alert" className="workspace-notice error">{error}</div>}
    {!data || !frame ? <p className="experiment-loading">正在加载原图复核包…</p> : <div className="annotation-layout">
      <main className="annotation-main">
        <p>点击上臂与前臂连接处的<strong>肘关节中心</strong>修正参考点。看不清时选择“遮挡”或“不确定”。</p>
        <div className="annotation-toolbar">
          <button disabled={index === 0 || busy} onClick={() => setIndex(index - 1)}>上一帧</button>
          <strong>第 {frame.index} 帧 · {index + 1} / {data.frames.length}</strong>
          <button disabled={index === data.frames.length - 1 || busy} onClick={() => setIndex(index + 1)}>下一帧</button>
          <button aria-pressed={full} onClick={() => setFull(value => !value)}>{full ? '局部放大' : '查看全图'}</button>
        </div>
        <div className={`annotation-image ${full ? 'full-image' : ''}`}>
          <canvas ref={canvas} onClick={markPoint} aria-label="点击修正持拍右臂肘关节中心" />
          {!image && <p role="status">正在读取原图…</p>}
        </div>
        <p className="annotation-caption">橙色十字为待复核点，虚线圆表示主观不确定范围。原视频 {frame.source_t.toFixed(3)} 秒。</p>
      </main>
      <aside className="annotation-controls">
        <h2>当前标注</h2>
        <p>{statusNames[frame.status]} · {frame.confirmed ? '已确认' : '待本人确认'}</p>
        {frame.xy && <p>原图坐标 ({frame.xy[0].toFixed(1)}, {frame.xy[1].toFixed(1)})</p>}
        <div className="annotation-toolbar">
          <button disabled={busy} onClick={() => changeFrame({ status: 'occluded', xy: null, uncertainty_px: null })}>遮挡</button>
          <button disabled={busy} onClick={() => changeFrame({ status: 'uncertain', xy: null, uncertainty_px: null })}>不确定</button>
          <button disabled={busy} onClick={() => changeFrame({ status: 'unreviewed', xy: null, uncertainty_px: null })}>清除本帧</button>
        </div>
        {frame.xy && <label>不确定半径（原图像素）<input type="number" min={1} max={100} step={1}
          value={frame.uncertainty_px ?? 8} disabled={busy}
          onChange={event => changeFrame({ uncertainty_px: Math.max(1, Number(event.target.value) || 1) })} /></label>}
        <label>本帧备注<textarea value={frame.note} maxLength={500} disabled={busy}
          onChange={event => changeFrame({ note: event.target.value })} /></label>
        <button className="primary" disabled={!image || busy || frame.status === 'unreviewed'} onClick={confirmFrame}>
          <Check size={16} />确认本帧并继续
        </button>
        <h2>复核进度 {confirmed} / {data.frames.length}</h2>
        <div className="annotation-frames">{data.frames.map((point, position) => <button key={point.index}
          aria-pressed={position === index} aria-label={`第 ${point.index} 帧${point.confirmed ? ' 已确认' : ' 待确认'}`}
          disabled={busy} onClick={() => setIndex(position)}>
          {point.confirmed && <Check size={12} />}#{point.index}
        </button>)}</div>
        <label>复核者姓名<input value={data.reviewer} maxLength={100} disabled={busy} onChange={event => {
          setData({ ...data, reviewer: event.target.value }); setDirty(true); setAttested(false)
        }} /></label>
        <label className="annotation-attest"><input type="checkbox" checked={attested} disabled={busy || !complete}
          onChange={event => setAttested(event.target.checked)} />我已逐帧查看原图，确认这些点或不可见状态。</label>
        <p className="annotation-caption">初始点来自 AI 目测。提交后记录为 AI 辅助人工复核，定位结果仍需结合不确定范围解读。</p>
        <div className="annotation-toolbar">
          <button disabled={busy} onClick={() => void save(false)}><Save size={16} />保存草稿</button>
          <button className="primary" disabled={busy || !complete || !attested || !data.reviewer.trim()}
            onClick={() => void save(true)}>完成人工复核</button>
        </div>
        {message && <p role="status">{message}</p>}
      </aside>
    </div>}
  </div>
}
