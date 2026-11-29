import { useEffect, useRef, useState, type MouseEvent } from 'react'
import { request } from './types'

const joints = ['shoulder', 'elbow', 'wrist'] as const
type Joint = typeof joints[number]
const names: Record<Joint, string> = { shoulder: '肩', elbow: '肘', wrist: '腕' }
const colors: Record<Joint, string> = { shoulder: '#82d9fa', elbow: '#ffbd64', wrist: '#de9df6' }
type Point = { status: 'visible' | 'occluded' | 'uncertain' | 'unreviewed'; xy: number[] | null; uncertainty_px: number | null }
type Frame = { index: number; t: number; source_t: number; image_url: string; confirmed: boolean; note: string;
  joints: Record<Joint, Point>; prediction: { angle: number | null; joints: Record<Joint, { xy: number[] | null; usable: boolean }> } }
type Stats = { count: number; mean: number | null; median: number | null; max: number | null }
type Summary = { provisional: boolean; frame_count: number; model_angle_frames: number; sample_count: number; confirmed: number;
  joints: Record<Joint, Stats & { reference_visible: number; within_subjective_radius: number }>;
  angle: Stats; comparisons: { index: number; reference_angle: number | null; model_angle: number | null;
    angle_error: number | null; distance_px: Record<Joint, number | null> }[] }
type Enhanced = { model: string; run_sha256: string; summary: Summary; evaluation_scope: string;
  predictions: { index: number; prediction: Frame['prediction'] }[];
  paired_angle_comparison: { count: number; mean_gain: number | null;
    improved: { index: number; before: number; after: number; gain: number }[];
    worsened: { index: number; before: number; after: number; gain: number }[] } }
type State = { schema: string; dataset_id: string; dataset_title: string; source_sha256: string; run_sha256: string; revision: string; kind: 'ai' | 'draft' | 'human';
  diagnostic_report_url?: string;
  comparison_labels?: { baseline: string; comparison: string };
  review_protocol?: 'predeclared_holdout' | 'posthoc_reference_audit';
  reviewer: string; reviewed_at: string | null; hand: string; crop: number[]; media_url: string;
  video: { width: number; height: number; fps: number; frame_count: number; duration: number }; model: string;
  source: { url: string | null; title: string; path?: string }; selection: { description: string }; frames: Frame[];
  summary: Summary; enhanced: Enhanced | null }
type Dataset = { id: string; title: string; available: boolean; kind?: State['kind']; confirmed?: number; sample_count?: number }
const number = (v: number | null | undefined, suffix = '') => v == null ? '—' : `${v.toFixed(1)}${suffix}`

export default function ArmValidation({ onClose }: { onClose: () => void }) {
  const [data, setData] = useState<State | null>(null)
  const [datasets, setDatasets] = useState<Dataset[]>([])
  const [dataset, setDataset] = useState('')
  const [index, setIndex] = useState(0)
  const [joint, setJoint] = useState<Joint>('shoulder')
  const [tab, setTab] = useState<'review' | 'summary'>('review')
  const [image, setImage] = useState<HTMLImageElement | null>(null)
  const [full, setFull] = useState(false)
  const [detail, setDetail] = useState(false)
  const [modelView, setModelView] = useState<'full' | 'heavy'>('heavy')
  const [overlay, setOverlay] = useState(false)
  const [dirty, setDirty] = useState(false)
  const [attested, setAttested] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [message, setMessage] = useState('')
  const canvas = useRef<HTMLCanvasElement>(null)
  const frame = data?.frames[index]
  const isHoldout = data?.review_protocol === 'predeclared_holdout'
  const isReferenceAudit = data?.review_protocol === 'posthoc_reference_audit'
  const resultsLocked = (isHoldout || isReferenceAudit) && data?.kind !== 'human'
  const display = data?.enhanced && modelView === 'heavy' ? data.enhanced : data
  const baselineName = data?.comparison_labels?.baseline ?? '原始 Full'
  const comparisonName = data?.comparison_labels?.comparison ?? '增强 Heavy'
  const modelName = data?.enhanced && modelView === 'heavy' ? comparisonName : baselineName
  const prediction = data?.enhanced && modelView === 'heavy'
    ? data.enhanced.predictions.find(row => row.index === frame?.index)?.prediction : frame?.prediction
  const savedComparison = display?.summary.comparisons.find(row => row.index === frame?.index)
  const armPoints = frame ? joints.flatMap(key => frame.joints[key].xy ? [frame.joints[key].xy!] : []) : []
  const crop = detail && data && armPoints.length ? [
    Math.max(0, Math.floor(Math.min(...armPoints.map(p => p[0])) - 65)),
    Math.max(0, Math.floor(Math.min(...armPoints.map(p => p[1])) - 65)),
    Math.min(data.video.width, Math.ceil(Math.max(...armPoints.map(p => p[0])) + 65)),
    Math.min(data.video.height, Math.ceil(Math.max(...armPoints.map(p => p[1])) + 65)),
  ] : full || !data ? [0, 0, data?.video.width ?? 720, data?.video.height ?? 1280] : data.crop
  const confirmed = data?.frames.filter(f => f.confirmed).length ?? 0
  const complete = !!data && confirmed === data.frames.length
  const point = frame?.joints[joint]
  useEffect(() => {
    const controller = new AbortController()
    request<{ datasets: Dataset[]; default_id: string }>('/experiments/arm-validation/datasets', { signal: controller.signal }).then(next => {
      setDatasets(next.datasets); setDataset(next.default_id)
    })
      .catch(e => { if (!controller.signal.aborted) setError(e.message) })
    return () => controller.abort()
  }, [])
  useEffect(() => {
    if (!dataset) return
    const controller = new AbortController()
    setData(null); setImage(null); setError(''); setMessage(''); setIndex(0); setJoint('shoulder')
    setTab('review'); setFull(false); setDetail(false); setOverlay(false); setAttested(false); setDirty(false)
    setModelView(dataset === 'original' ? 'heavy' : 'full')
    request<State>(`/experiments/arm-validation?dataset=${encodeURIComponent(dataset)}`, { signal: controller.signal })
      .then(next => { if (!controller.signal.aborted) setData(next) })
      .catch(e => { if (!controller.signal.aborted) setError(e.message) })
    return () => controller.abort()
  }, [dataset])
  useEffect(() => {
    setImage(null)
    if (!frame) return
    let cancelled = false
    const next = new Image()
    next.onload = () => { if (!cancelled) setImage(next) }
    next.onerror = () => { if (!cancelled) setError('原图读取失败，请重新打开验证页。') }
    next.src = frame.image_url
    return () => { cancelled = true }
  }, [frame?.image_url])
  useEffect(() => {
    const element = canvas.current
    if (!element || !frame || !prediction) return
    const ctx = element.getContext('2d')!
    const [x0, y0, x1, y1] = crop
    element.width = x1 - x0; element.height = y1 - y0
    if (!image) return
    ctx.drawImage(image, x0, y0, x1 - x0, y1 - y0, 0, 0, x1 - x0, y1 - y0)
    const line = (points: (number[] | null)[], color: string, dash: number[]) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.setLineDash(dash)
      for (let i = 1; i < points.length; i++) {
        const a = points[i - 1], b = points[i]
        if (a && b) { ctx.beginPath(); ctx.moveTo(a[0] - x0, a[1] - y0); ctx.lineTo(b[0] - x0, b[1] - y0); ctx.stroke() }
      }
    }
    if (overlay && !resultsLocked) line(joints.map(key => prediction.joints[key].usable ? prediction.joints[key].xy : null), '#73ec90', [6, 5])
    line(joints.map(key => frame.joints[key].xy), '#ffffffaa', [])
    for (const key of joints) {
      const p = frame.joints[key]
      if (!p.xy) continue
      const [x, y] = [p.xy[0] - x0, p.xy[1] - y0]
      ctx.strokeStyle = colors[key]; ctx.lineWidth = key === joint ? 3 : 2; ctx.setLineDash([])
      ctx.beginPath(); ctx.moveTo(x - 7, y); ctx.lineTo(x + 7, y); ctx.moveTo(x, y - 7); ctx.lineTo(x, y + 7); ctx.stroke()
      ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.arc(x, y, p.uncertainty_px ?? 8, 0, Math.PI * 2); ctx.stroke()
      ctx.font = '18px sans-serif'; ctx.fillStyle = colors[key]; ctx.fillText(names[key], x + 10, y - 10)
    }
  }, [image, frame, prediction, joint, full, detail, overlay, tab, resultsLocked])
  useEffect(() => {
    const fn = (event: BeforeUnloadEvent) => { if (dirty) { event.preventDefault(); event.returnValue = '' } }
    window.addEventListener('beforeunload', fn)
    return () => window.removeEventListener('beforeunload', fn)
  }, [dirty])
  const update = (changes: Partial<Frame>) => {
    if (!data || busy) return
    setData({ ...data, frames: data.frames.map((f, i) => i === index ? { ...f, ...changes, confirmed: false } : f) })
    setDirty(true); setAttested(false); setMessage('有未保存的修改；汇总在保存后更新。')
  }
  const changePoint = (changes: Partial<Point>) => {
    if (frame) update({ joints: { ...frame.joints, [joint]: { ...frame.joints[joint], ...changes } } })
  }
  const mark = (event: MouseEvent<HTMLCanvasElement>) => {
    if (!image || !data || busy) return
    const rect = event.currentTarget.getBoundingClientRect()
    const x = crop[0] + (event.clientX - rect.left) / rect.width * (crop[2] - crop[0])
    const y = crop[1] + (event.clientY - rect.top) / rect.height * (crop[3] - crop[1])
    changePoint({ status: 'visible', xy: [Math.min(data.video.width - .1, Math.max(0, Math.round(x * 10) / 10)),
      Math.min(data.video.height - .1, Math.max(0, Math.round(y * 10) / 10))], uncertainty_px: point?.uncertainty_px ?? 8 })
  }
  const save = async (finish: boolean) => {
    if (!data || busy) return
    setBusy(true); setError(''); setMessage('')
    try {
      const next = await request<State>(`/experiments/arm-validation/annotations?dataset=${encodeURIComponent(data.dataset_id)}`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({
          dataset_id: data.dataset_id, source_sha256: data.source_sha256, run_sha256: data.run_sha256, revision: data.revision,
          reviewer: data.reviewer, frames: data.frames, complete: finish, human_attestation: finish && attested,
        }),
      })
      setData(next); setDirty(false); setAttested(false)
      setDatasets(items => items.map(item => item.id === next.dataset_id ? { ...item, kind: next.kind, confirmed: next.summary.confirmed, sample_count: next.summary.sample_count } : item))
      setMessage(finish ? '人工复核已保存，汇总已更新。' : '草稿已保存，汇总已更新。')
      if (finish) setTab('summary')
    } catch (e) { setError((e as Error).message) } finally { setBusy(false) }
  }
  const close = () => { if (!dirty || window.confirm('有未保存的修改，确定返回吗？')) onClose() }
  return <div className="experiment-workbench arm-validation">
    <header className="app-header"><button disabled={busy} onClick={close}>返回实验复盘</button><h1>新视频 · 肩肘腕验证</h1>
      <span className="experiment-tag">{data?.kind === 'human' ? 'AI 辅助 · 已人工复核' : 'AI 参考 · 待人工复核'}</span></header>
    {error && <p className="workspace-notice error" role="alert">{error}</p>}
    {message && <p className="workspace-notice" role="status">{message}</p>}
    {!!datasets.length && <div className="arm-dataset-switch"><label>验证样本<select aria-label="验证样本" value={dataset} disabled={busy || (!data && !error)} onChange={e => {
      if (!dirty || window.confirm('当前样本有未保存修改，确定切换吗？')) setDataset(e.target.value)
    }}>{datasets.map(item => <option key={item.id} value={item.id} disabled={!item.available}>{item.title} · {item.available ? `${item.kind === 'human' ? '已人工复核' : '待人工复核'} ${item.confirmed}/${item.sample_count}` : '尚未准备'}</option>)}</select></label>
      {data && <p>{data.selection.description}</p>}</div>}
    {!data || !frame || !display ? <p className="experiment-loading">{error ? '请返回后重新打开。' : '正在校验新视频与标注包…'}</p> : <>
      <nav className="experiment-pages"><button aria-pressed={tab === 'review'} onClick={() => setTab('review')}>三点人工复核</button>
        <button disabled={resultsLocked} title={resultsLocked ? '完成人工复核后显示算法结果' : undefined} aria-pressed={tab === 'summary'} onClick={() => setTab('summary')}>定位与肘角汇总</button></nav>
      {isReferenceAudit && <p className="workspace-notice">这是查看误差后提出的标注修正，{data.kind === 'human' ? '已完成人工复核' : '需重新人工确认'}，不属于独立测试。原 C 段 15 帧复核与冻结算法输出完整保留；本入口的保存只影响这份单独复核记录。</p>}
      {resultsLocked && <p className="workspace-notice">{isReferenceAudit ? '请按原图核对修正建议；长袖或运动模糊使关节中心无法判断时，请标为不确定。' : 'v5 已冻结。请先按原图核对 AI 参考；'}填写姓名并点击“完成人工复核”后，再显示算法对照和误差，减少算法结果对标注的影响。</p>}
      {data.enhanced && !resultsLocked && <div className="arm-model-switch"><span>算法对照</span>
        <button aria-pressed={modelView === 'full'} onClick={() => setModelView('full')}>{baselineName}</button>
        <button aria-pressed={modelView === 'heavy'} onClick={() => setModelView('heavy')}>{comparisonName}</button>
        <span>整段运行 · 共用{data.kind === 'human' ? '已保存的人工参考' : '待人工复核的 AI 参考'}</span></div>}
      {tab === 'review' || resultsLocked ? <div className="annotation-layout">
        <main className="annotation-main">
          <p>逐一选择<strong>右肩、右肘、右腕</strong>，点击原图修正关节中心；看不清的点请标为遮挡或不确定，再确认整帧。</p>
          <div className="annotation-toolbar"><button disabled={!index || busy} onClick={() => setIndex(index - 1)}>上一帧</button>
            <strong>第 {frame.index} 帧 · {index + 1} / {data.frames.length}</strong>
            <button disabled={index === data.frames.length - 1 || busy} onClick={() => setIndex(index + 1)}>下一帧</button>
            <button aria-pressed={full} onClick={() => { setFull(!full); setDetail(false) }}>{full ? '局部放大' : '查看全图'}</button>
            <button aria-pressed={detail} onClick={() => { setDetail(!detail); setFull(false) }}>放大右臂</button>
            <button disabled={resultsLocked} aria-pressed={overlay && !resultsLocked} onClick={() => setOverlay(!overlay)}>算法对照{overlay && !resultsLocked ? '开' : '关'}</button></div>
          <div className="annotation-toolbar">{joints.map(key => <button key={key} aria-pressed={joint === key} onClick={() => setJoint(key)} style={{ borderColor: colors[key] }}>右{names[key]}</button>)}</div>
          <div className={`annotation-image ${full ? 'full-image' : ''}`} style={detail ? { maxWidth: `min(100%, ${(crop[2] - crop[0]) / (crop[3] - crop[1]) * 58}vh)` } : undefined}><canvas ref={canvas} onClick={mark} aria-label={`点击修正右${names[joint]}关节中心`} />
            {!image && <p role="status">正在加载原图…</p>}</div>
          <p className="annotation-caption">彩色十字为参考点，虚线圆为主观不确定半径；{resultsLocked ? '算法对照将在完成人工复核后开放。' : `绿色虚线为开启后的${modelName}对照。`}原片 {frame.source_t.toFixed(3)} 秒。</p>
          {resultsLocked ? <details><summary>查看所选原片 · {data.source.title}</summary><video controls preload="metadata" src={data.media_url} style={{ maxHeight: 500, maxWidth: '100%' }} /></details> : data.comparison_labels && !overlay && !frame.confirmed ? <p>先按原图核对参考点；开启“算法对照”可查看候选结果。AI 参考尚未经过本人确认。</p> :
            <p>已保存参考角 {number(savedComparison?.reference_angle, '°')} · {modelName} {number(savedComparison?.model_angle, '°')} · 绝对误差 {number(savedComparison?.angle_error, '°')}{dirty && '（有未保存修改，数值待保存后更新）'}</p>}
        </main>
        <aside className="annotation-controls"><h2>右{names[joint]} · {frame.confirmed ? '本帧已确认' : '待本人确认'}</h2>
          <p>{point?.status === 'visible' ? `坐标 (${point.xy?.map(v => v.toFixed(1)).join(', ')})` : { occluded: '遮挡', uncertain: '不确定', unreviewed: '待处理' }[point?.status ?? 'unreviewed']}</p>
          <div className="annotation-toolbar">{(['occluded', 'uncertain', 'unreviewed'] as const).map(status => <button disabled={busy} key={status} onClick={() => changePoint({ status, xy: null, uncertainty_px: null })}>{ { occluded: '遮挡', uncertain: '不确定', unreviewed: '清除此点' }[status]}</button>)}</div>
          {point?.xy && <label>不确定半径（原图像素）<input type="number" min={1} max={100} disabled={busy} value={point.uncertainty_px ?? 8} onChange={e => changePoint({ uncertainty_px: Math.min(100, Math.max(1, Number(e.target.value) || 1)) })} /></label>}
          <label>本帧备注<textarea maxLength={500} disabled={busy} value={frame.note} onChange={e => update({ note: e.target.value })} /></label>
          <button className="primary" disabled={busy || !image || joints.some(key => frame.joints[key].status === 'unreviewed')} onClick={() => {
            setData({ ...data, frames: data.frames.map((f, i) => i === index ? { ...f, confirmed: true } : f) })
            setDirty(true); setAttested(false); setMessage('本帧三个点已确认，保存草稿可保留进度。'); setIndex(Math.min(index + 1, data.frames.length - 1)); setJoint('shoulder')
          }}>确认本帧三点并继续</button>
          <h2>复核进度 {confirmed} / {data.frames.length}</h2><div className="annotation-frames">{data.frames.map((f, i) => <button key={f.index} disabled={busy} aria-pressed={i === index} onClick={() => setIndex(i)}>{f.confirmed ? '✓ ' : ''}#{f.index}</button>)}</div>
          <label>复核者姓名<input maxLength={100} value={data.reviewer} disabled={busy} onChange={e => { setData({ ...data, reviewer: e.target.value }); setDirty(true); setAttested(false) }} /></label>
          <label className="annotation-attest"><input type="checkbox" disabled={busy || !complete} checked={attested} onChange={e => setAttested(e.target.checked)} />我已逐帧核对肩、肘、腕的位置或不可见状态。</label>
          <div className="annotation-toolbar"><button disabled={busy} onClick={() => void save(false)}>保存草稿</button>
            <button className="primary" disabled={busy || !complete || !attested || !data.reviewer.trim()} onClick={() => void save(true)}>完成人工复核</button></div>
          <p className="annotation-caption">每帧确认覆盖三个点。更改任一点会取消本帧确认；最终提交后自动更新汇总。</p>
        </aside>
      </div> : <main className="arm-summary">
        <h2>{display.summary.provisional ? 'AI 参考对照 · 等待人工确认' : 'AI 辅助人工复核对照'} · {modelName}</h2>
        <p>{data.selection.description}</p><p>复核 {display.summary.confirmed}/{display.summary.sample_count} 帧 · 算法整段有效肘角 {display.summary.model_angle_frames}/{display.summary.frame_count} 帧。{dirty && '当前有未保存修改，下表仍为上次保存结果。'}</p>
        {data.enhanced && <section className="arm-model-comparison">
          <h3>{data.comparison_labels ? `${baselineName} 与 ${comparisonName} · ${isHoldout ? '新视频验证' : isReferenceAudit ? '诊断后参考对照' : '补充帧对照'}` : 'Full 与 Heavy 的整段对照'}</h3>
          <p>{data.comparison_labels ? data.enhanced.evaluation_scope : data.dataset_id === 'original' ? '为检查 #52 的定位偏差，使用现有增强模型重跑全部 60 帧。两版使用相同人工参考与测量公式；这是查看失败帧后的同片诊断。' : `两个模型与参数在本轮推理前固定；同一示范者的两个新片段。当前使用${data.kind === 'human' ? '已保存的 AI 辅助人工复核参考' : '待人工确认的 AI 参考'}进行对照。`}</p>
          <div className="arm-table"><table><thead><tr><th>模型</th><th>有效对照</th><th>肘角平均绝对误差</th><th>肘角最大误差</th><th>{data.dataset_id === 'original' ? '#52 角度 / 误差' : '最大误差帧：角度 / 误差'}</th></tr></thead><tbody>{[
            [baselineName, data.summary], [comparisonName, data.enhanced.summary],
          ].map(([label, value]) => { const summary = value as Summary; const row = data.dataset_id === 'original' ? summary.comparisons.find(r => r.index === 52) : [...summary.comparisons].filter(r => r.angle_error !== null).sort((a, b) => b.angle_error! - a.angle_error!)[0]
            return <tr key={label as string}><th>{label as string}</th><td>{summary.angle.count} 帧</td><td>{number(summary.angle.mean, '°')}</td><td>{number(summary.angle.max, '°')}</td><td>{row ? <button onClick={() => { setIndex(data.frames.findIndex(f => f.index === row.index)); setModelView(label === baselineName ? 'full' : 'heavy'); setTab('review'); setDetail(true); setFull(false); setOverlay(true); window.scrollTo({ top: 0 }) }}>#{row.index} · {number(row.model_angle, '°')} / {number(row.angle_error, '°')} · 回看</button> : '无有效参考角'}</td></tr>
          })}</tbody></table></div>
          <p>共同有效 {data.enhanced.paired_angle_comparison.count} 帧：角度误差减少 {data.enhanced.paired_angle_comparison.improved.length} 帧，增加 {data.enhanced.paired_angle_comparison.worsened.length} 帧；平均减少 {number(data.enhanced.paired_angle_comparison.mean_gain, '°')}。</p>
          <p>误差增加的帧（{baselineName} → {comparisonName}）：{data.enhanced.paired_angle_comparison.worsened.map(row => `#${row.index}：${number(row.before, '°')} → ${number(row.after, '°')}`).join('；') || '无'}。</p>
          {data.diagnostic_report_url && <p><a href={data.diagnostic_report_url} target="_blank" rel="noreferrer">查看 Heavy 逐帧候选诊断报告（实验）</a></p>}
        </section>}
        <p>位置误差按原图像素计算；肘角为肩—肘—腕的二维夹角。不可见参考点、低置信预测和被质量筛查排除的角度不计入误差，缺失不按零误差处理。</p>
        <div className="arm-table"><table><thead><tr><th>关节</th><th>可比较 / 可见参考</th><th>平均误差</th><th>中位误差</th><th>最大误差</th><th>主观半径内</th></tr></thead><tbody>{joints.map(key => {
          const s = display.summary.joints[key]
          return <tr key={key}><th>右{names[key]}</th><td>{s.count} / {s.reference_visible}</td><td>{number(s.mean, ' px')}</td><td>{number(s.median, ' px')}</td><td>{number(s.max, ' px')}</td><td>{s.within_subjective_radius} / {s.count}</td></tr>
        })}</tbody></table></div>
        <p><strong>肘角平均绝对误差 {number(display.summary.angle.mean, '°')}</strong> · 中位 {number(display.summary.angle.median, '°')} · 最大 {number(display.summary.angle.max, '°')} · 有效对照 {display.summary.angle.count} 帧</p>
        {display.summary.comparisons.some(row => row.reference_angle === null) && <p className="inline-warning">以下帧缺少完整三点参考，当前角度误差不能评价这些帧：{display.summary.comparisons.filter(row => row.reference_angle === null).map(row => `#${row.index}`).join('、')}。算法给出角度也不代表已验证准确。</p>}
        <div className="arm-table"><table><thead><tr><th>帧</th><th>肩误差 px</th><th>肘误差 px</th><th>腕误差 px</th><th>参考角</th><th>算法角</th><th>绝对误差</th></tr></thead><tbody>{display.summary.comparisons.map((row, i) => <tr key={row.index}><td><button onClick={() => { setIndex(i); setTab('review') }}>#{row.index} 复核</button></td>{joints.map(key => <td key={key}>{number(row.distance_px[key])}</td>)}<td>{number(row.reference_angle, '°')}</td><td>{number(row.model_angle, '°')}</td><td>{number(row.angle_error, '°')}</td></tr>)}</tbody></table></div>
        <p>{isHoldout ? '本组在 v5 冻结后预先选定，AI 原图参考先于新片推理完成；本人最终复核前不显示算法对照。两版共用同一份参考，属于同一示范者的新来源片段验证。' : isReferenceAudit ? '本组是查看误差后的参考修正复核，两版算法输出均复用冻结结果；参考变化导致的误差变化不代表算法改善，原 C 段评估记录独立保留。' : data.comparison_labels ? `本组是查看候选结果后补选的帧，AI 目测原图提供参考，${data.kind === 'human' ? '已由本人复核' : '尚待本人复核'}；两版共用同一份参考，不能视为独立测试。` : <>初始参考点在 Full 推理前由 AI 目测原图准备，{data.kind === 'human' ? '之后经本人确认' : '目前尚待本人确认'}；Heavy 使用同一版参考评估。</>}少量片段与抽样帧只能检验本样本，不代表总体精度或三维关节角，暂不自动批准测量功能。</p>
        <p>{display.model} · {data.video.width} × {data.video.height} · {data.video.fps.toFixed(2)} fps<br />复核者：{data.reviewer || '待填写'} · {data.reviewed_at ? new Date(data.reviewed_at).toLocaleString('zh-CN') : '尚未保存人工复核'}</p>
        <p>{data.source.url ? <a href={data.source.url} target="_blank" rel="noreferrer">原视频：{data.source.title}</a> : <>本地原视频：{data.source.title}<br /><small>{data.source.path}</small></>}</p>
        <details><summary>查看所选片段</summary><video controls preload="metadata" src={data.media_url} style={{ maxHeight: 500, maxWidth: '100%' }} /></details>
        <p><a href={`/api/experiments/arm-validation/summary?dataset=${encodeURIComponent(data.dataset_id)}&revision=${encodeURIComponent(data.revision)}${data.enhanced ? `&comparison=${data.enhanced.run_sha256}` : ''}`} download>导出本次验证数据 JSON{data.enhanced ? `（含 ${baselineName} / ${comparisonName}）` : ''}</a></p>
      </main>}
    </>}
  </div>
}
