import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowLeft, Pause, Play, SkipBack, SkipForward } from 'lucide-react'
import Player from './Player'
import ExperimentAnnotations from './ExperimentAnnotations'
import ExperimentSummary from './ExperimentSummary'
import ArmValidation from './ArmValidation'
import { request } from './types'
import { frameIndexAt, reasonText, reviewPose, seekFrameTime, unavailableRanges, variantNames, type Experiment, type Variant } from './experiment'

export default function ExperimentWorkbench({ onClose }: { onClose: () => void }) {
  const [data, setData] = useState<Experiment | null>(null)
  const [error, setError] = useState('')
  const [attempt, setAttempt] = useState(0)
  const [variant, setVariant] = useState<Variant>('baseline')
  const [time, setTime] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(.5)
  const [skeleton, setSkeleton] = useState(true)
  const [human, setHuman] = useState(true)
  const [zoom, setZoom] = useState(true)
  const [reviewing, setReviewing] = useState(false)
  const [summaryView, setSummaryView] = useState(false)
  const [armValidation, setArmValidation] = useState(false)
  const video = useRef<HTMLVideoElement>(null)
  const updateTime = useCallback((t: number) => setTime(t), [])
  useEffect(() => {
    const controller = new AbortController(); setError('')
    request<Experiment>('/experiments/elbow-v5', { signal: controller.signal }).then(setData).catch(e => {
      if (!controller.signal.aborted) setError(e.message)
    })
    return () => controller.abort()
  }, [attempt])
  const index = data ? frameIndexAt(data.frames, time) : 0
  const frame = data?.frames[index]
  const ref = data?.references.find(r => r.index === index)
  const ranges = data ? unavailableRanges(data.frames, data.video.duration) : []
  const rebuilt = data?.provenance?.kind === 'rebuilt'
  const referenceName = data?.annotations
    ? { ai: 'AI 参考', draft: '复核草稿', human: '人工标注' }[data.annotations.kind] : '人工标注'
  const reviewComplete = data?.annotations?.kind === 'human'
  const variantDescriptions: Record<Variant, string> = {
    baseline: rebuilt ? '本机重建基线' : '冻结实验基线', v4: '存档坐标', v5: '分段复核',
  }
  const keyframes = data?.keyframes ?? [3, 4, 69, 70, 75, 76, 77, 78, 79, 92, 93].map(i => ({
    index: i, label: ({ 3: '进入外侧', 4: '进入内侧', 69: '退出前', 70: '修正开始', 75: '退出前标注', 76: '末个有效帧', 77: '闪白开始', 78: '闪白', 79: '恢复待确认', 92: '单帧支持', 93: '片段结束' } as Record<number, string>)[i],
  }))
  const seekIndex = (i: number) => {
    if (!data || !video.current) return
    video.current.pause()
    const t = seekFrameTime(data.frames[Math.max(0, Math.min(i, data.frames.length - 1))], data.video.duration)
    video.current.currentTime = t; setTime(t)
  }
  const play = async () => {
    const el = video.current
    if (!el || !data) return
    if (!el.paused) { el.pause(); return }
    if (el.ended || time >= data.video.duration - .01) el.currentTime = 0
    el.playbackRate = speed
    try { await el.play() } catch { setError('视频尚未就绪，请稍后重试播放。') }
  }
  useEffect(() => { if (video.current) video.current.playbackRate = speed }, [speed])
  useEffect(() => {
    if (reviewing || summaryView || armValidation) return
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement)?.closest('button, input, select, textarea') || e.ctrlKey || e.metaKey || e.altKey) return
      if (e.code === 'Space') { e.preventDefault(); void play() }
      if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') { e.preventDefault(); seekIndex(index + (e.key === 'ArrowLeft' ? -1 : 1)) }
      if (e.key.toLowerCase() === 'b') setSkeleton(s => !s)
    }
    window.addEventListener('keydown', key); return () => window.removeEventListener('keydown', key)
  })
  const selectVariant = (v: Variant) => { video.current?.pause(); setVariant(v) }
  const closeReview = () => { setReviewing(false); setTime(0); setAttempt(value => value + 1) }

  if (reviewing) return <ExperimentAnnotations onClose={closeReview} onCompleted={closeReview} />
  if (armValidation) return <ArmValidation onClose={() => { setArmValidation(false); setTime(0) }} />

  return <div className="experiment-workbench">
    <header className="app-header"><button onClick={onClose}><ArrowLeft size={16} />返回工作台</button><h1>侧面肘点复盘</h1><span className="experiment-tag">{rebuilt ? `本机重建 · ${reviewComplete ? '已人工复核' : '待人工复核'}` : '实验预览'}</span></header>
    {error && <div className="workspace-notice error" role="alert"><span>{error}</span><button onClick={() => setAttempt(n => n + 1)}>重新加载</button></div>}
    {!data ? <p className="experiment-loading" role="status">{error ? '实验预览暂不可用；普通视频分析不受影响。' : '正在校验并加载实验视频与骨架…'}</p> : <>
      <nav className="experiment-pages" aria-label="实验页面">
        <button aria-pressed={!summaryView} onClick={() => setSummaryView(false)}>视频复盘</button>
        <button aria-pressed={summaryView} disabled={!data.summary} onClick={() => { video.current?.pause(); setSummaryView(true) }}>实验汇总</button>
        <button onClick={() => { video.current?.pause(); setArmValidation(true) }}>新视频验证</button>
      </nav>
      {summaryView && data.summary && <ExperimentSummary data={data.summary} onSeek={(i, v) => {
        setSummaryView(false); setVariant(v); seekIndex(i); window.scrollTo({ top: 0 })
      }} />}
      <div className="experiment-layout" hidden={summaryView}>
        <main className="experiment-main">
          <div className="experiment-toolbar">
            <div className="view-switch" aria-label="实验骨架版本">{(Object.keys(variantNames) as Variant[]).map(v => <button key={v} aria-pressed={variant === v} onClick={() => selectVariant(v)}>{variantNames[v]}</button>)}</div>
            <div className="experiment-options"><button aria-pressed={skeleton} onClick={() => setSkeleton(v => !v)}>骨架</button><button disabled={!data.references.length} aria-pressed={human && !!data.references.length} onClick={() => setHuman(v => !v)}>{referenceName}</button><button aria-pressed={zoom} onClick={() => setZoom(v => !v)}>{zoom ? '查看全画面' : '局部放大'}</button></div>
          </div>
          <div className={`experiment-viewer ${zoom ? 'detail-view' : ''}`}>
            <Player videoRef={video} src={data.media_url} info={data.video} time={time}
              frames={frame ? [reviewPose(frame, variant)] : []} skeleton={skeleton} hand="right" diagnostic
              humanPoint={human && ref ? [ref.xy[0] / data.video.width, ref.xy[1] / data.video.height] : undefined}
              unavailableMessage={frame && !frame.review_valid ? variant === 'v5' ? `轨迹不可用：${reasonText(frame.reasons)}` : '此处属于 V5 不可用区间；当前仅展示存档骨架' : undefined}
              onTime={updateTime} onPlaying={setPlaying} onUpload={() => {}} />
          </div>
          <div className="experiment-legend"><span>金色为持拍臂 · 虚线为低置信待复核点{data.references.length > 0 && ` · 白色十字为${referenceName}`}</span><span>{ref ? `本帧有${referenceName}` : '本帧无参考点'}</span></div>
          <div className="transport-bar">
            <div className="timecode"><strong>第 {index} 帧</strong><span>片段 {frame?.t.toFixed(3)} s / 原视频 {frame?.source_t.toFixed(3)} s</span></div>
            <div className="transport-buttons"><button aria-label="实验上一帧" disabled={index === 0} onClick={() => seekIndex(index - 1)}><SkipBack size={17} /></button><button className="play-button" aria-label={playing ? '暂停实验视频' : '播放实验视频'} onClick={() => void play()}>{playing ? <Pause size={17} /> : <Play size={17} />}</button><button aria-label="实验下一帧" disabled={index === data.frames.length - 1} onClick={() => seekIndex(index + 1)}><SkipForward size={17} /></button></div>
            <select aria-label="实验播放速度" value={speed} onChange={e => setSpeed(Number(e.target.value))}>{[.25, .5, 1].map(s => <option key={s} value={s}>{s}×</option>)}</select>
          </div>
          <section className="experiment-timeline" aria-label="实验复核时间轴">
            <div className="section-heading"><h2>复核时间轴</h2><span>红色：V5 轨迹不可用 · 所有版本共用标记</span></div>
            <div className="experiment-track" aria-hidden="true"><div className="experiment-track-valid" />{ranges.map(r => <div className="experiment-gap" key={r.first} style={{ left: `${r.start / data.video.duration * 100}%`, width: `${(r.end - r.start) / data.video.duration * 100}%` }} />)}<i className="experiment-playhead" style={{ left: `${Math.min(time / data.video.duration * 100, 100)}%` }} /></div>
            <input type="range" aria-label="实验视频帧" min={0} max={data.frames.length - 1} step={1} value={index} onChange={e => seekIndex(Number(e.target.value))} />
            <div className="experiment-range-labels"><span>0.000 s</span><span>{data.video.duration.toFixed(3)} s</span></div>
            {ranges.map(r => <button className="experiment-gap-link" key={r.first} onClick={() => seekIndex(r.first)}>第 {r.first}–{r.last} 帧 · {reasonText(r.reasons)} · 点击定位</button>)}
          </section>
          <section className="experiment-keyframes"><h2>边界与关键帧</h2><div>{keyframes.map(({ index: i, label }) => <button key={i} aria-pressed={index === i} onClick={() => seekIndex(i)}>#{i}<small>{label}</small></button>)}</div></section>
        </main>
        <aside className="experiment-inspector" aria-label="实验检查器">
          <section><h2>当前帧状态</h2><strong className={frame?.review_valid ? 'experiment-valid-text' : 'experiment-gap-text'}>{frame?.review_valid ? 'V5 可连续复核' : 'V5 轨迹不可用'}</strong><p>{frame?.review_valid ? '可查看定位，不代表可用于动作测量。' : reasonText(frame?.reasons || [])}</p><p>当前为{variantNames[variant]}（{variantDescriptions[variant]}）</p></section>
          <section><h2>测量状态</h2><div className="measurement-row"><span>当前肘角</span><strong>—</strong></div><div className="measurement-row"><span>腕高范围</span><strong>—</strong></div><p>实验点尚未批准用于测量，本页不生成角度或腕高统计。不可用帧不补点、不跨段连接；正式分析保持原有规则。</p></section>
          <section>
            <h2>{referenceName}对照</h2>
            {ref ? <>
              <p>第 {index} 帧 · 白色十字为{referenceName}</p>
              {ref.uncertainty_px && <p>参考点主观不确定范围 ±{ref.uncertainty_px} 像素</p>}
              <table><caption>到参考点的二维距离（原图像素）</caption>
                <thead><tr><th>版本</th><th>距离</th></tr></thead>
                <tbody>{(Object.keys(variantNames) as Variant[]).map(v => <tr key={v}>
                  <th>{variantNames[v]}</th><td>{ref.distance_px[v]?.toFixed(2) ?? '—'} px</td>
                </tr>)}</tbody>
              </table>
            </> : <p>本帧没有参考点，可点击下方帧号查看已定位的点。</p>}
            {data.references.length > 0 && <div className="experiment-reference-list">
              {[...data.references].sort((a, b) => a.index - b.index).map(r => <button key={r.index}
                aria-pressed={index === r.index} onClick={() => seekIndex(r.index)}>#{r.index}</button>)}
            </div>}
            <p>共 {data.references.length} 帧已定位。{data.annotations?.kind === 'ai'
              ? 'AI 目测参考待人工确认。' : '参考点需要结合图像质量与定位不确定性解读。'}</p>
            {data.annotations && <>
              <p>人工确认进度 {data.annotations.confirmed} / {data.annotations.total}</p>
              <button className="primary" onClick={() => { video.current?.pause(); setReviewing(true) }}>
                人工复核 {data.annotations.total} 帧
              </button>
            </>}
          </section>
          <section><h2>样本范围</h2><p>{data.video.width} × {data.video.height} · 发布帧率 {data.video.fps} fps · {data.frames.length} 帧局部慢动作教学片段。</p>{rebuilt && <p>本次视频与三套骨架均在本机重新生成。{data.provenance?.source_url && <a href={data.provenance.source_url} target="_blank" rel="noreferrer">查看原视频</a>}</p>}<p>V5 使用前后帧信息进行离线对比。测量应用仍待验证。</p></section>
        </aside>
      </div>
    </>}
  </div>
}
