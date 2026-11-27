import { useEffect, useRef, useState, type Dispatch, type RefObject, type SetStateAction } from 'react'
import { Activity, ArrowDownToLine, BookOpen, Check, CircleHelp, Crosshair, Film, FolderOpen, Link2, LoaderCircle, Maximize, PanelLeftClose, PanelLeftOpen, PanelRightClose, PanelRightOpen, Pause, Play, Plus, RotateCcw, Save, ScanLine, SkipBack, SkipForward, Upload, X } from 'lucide-react'
import Player from './Player'
import Trace from './Trace'
import Timeline from './Timeline'
import FrameQuality from './FrameQuality'
import { qualityAt } from './poseQuality'
import { mediaUrl, timeLabel, type Clip, type Job, type Result, type Session } from './types'

type Setter<T> = Dispatch<SetStateAction<T>>
type Props = {
  state: {
    sessions: Session[]; session: Session | null; result: Result | null; validResult: Result | null;
    job: Job | null; active: boolean; time: number; refTime: number; playing: boolean; speed: number;
    skeleton: boolean; sync: boolean; loop: boolean; selecting: boolean; guide: boolean;
    busy: string; error: string; toast: string; dirty: boolean;
    health: { model_ready: boolean; heavy_model_ready?: boolean; ffmpeg_ready: boolean } | null;
  };
  refs: { trainInput: RefObject<HTMLInputElement | null>; refInput: RefObject<HTMLInputElement | null>; video: RefObject<HTMLVideoElement | null>; reference: RefObject<HTMLVideoElement | null> };
  actions: {
    openExperiment: () => void;
    loadSession: (session: Session) => Promise<void>; upload: (file: File, reference?: boolean) => Promise<void>;
    change: (patch: Partial<Session>) => void; saveAction: () => Promise<void>; analyse: () => Promise<void>;
    seek: (time: number) => void; updateTime: (time: number) => void; updateRefTime: (time: number) => void;
    togglePlay: () => Promise<void>; step: (direction: number) => void; mark: (kind: keyof Clip) => void; exportReport: () => void;
    setSpeed: Setter<number>; setSkeleton: Setter<boolean>; setSync: Setter<boolean>; setLoop: Setter<boolean>;
    setSelecting: Setter<boolean>; setGuide: Setter<boolean>; setError: Setter<string>; setToast: Setter<string>; setPlaying: Setter<boolean>;
  }
}

function Guide({ onClose }: { onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => { dialog.current?.showModal() }, [])
  return <dialog ref={dialog} className="guide-dialog" onCancel={onClose}>
    <header><h2>拍摄与复盘</h2><button onClick={onClose} aria-label="关闭使用说明"><X size={18} /></button></header>
    <div className="guide-content">
      <h3>拍摄条件</h3>
      <p>手机横向固定，建议 1080p / 60 fps。将头、脚和球拍活动范围完整拍入，避免移动机位或变焦。示范与训练视频尽量使用相同拍摄方向。</p>
      <h3>一次复盘的顺序</h3>
      <ol><li>导入训练视频，定位一次完整挥拍。</li><li>拖动时间轴两侧边界选段，标记挥拍关键时刻。</li><li>选择持拍手和拍摄方向，运行分析。</li><li>逐帧观察骨架与测量；可加入示范视频并对齐关键时刻。</li><li>记录观察，保存复盘或导出数据。</li></ol>
      <h3>快捷键</h3>
      <dl className="shortcut-list"><dt><kbd>Space</kbd></dt><dd>播放 / 暂停</dd><dt><kbd>←</kbd> <kbd>→</kbd></dt><dd>前 / 后一帧</dd><dt><kbd>I</kbd> <kbd>O</kbd></dt><dd>设为动作起点 / 终点</dd><dt><kbd>M</kbd></dt><dd>标记关键时刻</dd><dt><kbd>B</kbd></dt><dd>显示 / 隐藏骨架</dd><dt><kbd>Ctrl S</kbd></dt><dd>保存复盘</dd></dl>
      <p className="muted">当前版本每条记录分析一次挥拍。关键时刻由用户标记，测量是二维画面观测，不是触球识别或规范评分。</p>
    </div>
    <footer><button className="primary" onClick={onClose}>开始复盘</button></footer>
  </dialog>
}

export default function Workbench({ state: s, refs: r, actions: a }: Props) {
  const [libraryOpen, setLibraryOpen] = useState(() => window.innerWidth > 980)
  const [inspectorOpen, setInspectorOpen] = useState(() => window.innerWidth > 700)
  const [compare, setCompare] = useState(false)
  const [inspectorTab, setInspectorTab] = useState<'measure' | 'notes'>('measure')
  const [search, setSearch] = useState('')
  const { session, validResult, active } = s
  useEffect(() => {
    const fitPanels = () => {
      if (window.innerWidth <= 980) setLibraryOpen(false)
      if (window.innerWidth <= 700) setInspectorOpen(false)
    }
    window.addEventListener('resize', fitPanels)
    return () => window.removeEventListener('resize', fitPanels)
  }, [])
  useEffect(() => { if (window.innerWidth <= 980) setLibraryOpen(false) }, [session?.id])
  useEffect(() => { setCompare(Boolean(session?.reference)) }, [session?.id, session?.reference?.version])
  const records = s.sessions.filter(record => record.video.name.toLowerCase().includes(search.toLowerCase()))
  const importTrain = () => r.trainInput.current?.click()
  const importReference = () => session ? r.refInput.current?.click() : a.setToast('请先导入训练视频')
  const clip = session?.clip
  const frameQuality = qualityAt(validResult, s.time)
  const anchorQuality = validResult ? qualityAt(validResult, validResult.clip.anchor) : null

  return <div className="workbench">
    <input hidden ref={r.trainInput} type="file" accept="video/*,.mkv" onChange={e => { const file = e.target.files?.[0]; if (file) void a.upload(file); e.target.value = '' }} />
    <input hidden ref={r.refInput} type="file" accept="video/*,.mkv" onChange={e => { const file = e.target.files?.[0]; if (file) { setCompare(true); void a.upload(file, true) } e.target.value = '' }} />

    <header className="app-header">
      <a href="/" className="wordmark" aria-label="MotionAnalysis 首页"><span className="brand-glyph"><i /><i /><i /></span>MotionAnalysis</a>
      <button onClick={a.openExperiment} title="打开已验证样本的原始 / V4 / V5 对比">实验复盘</button>
      <span className="header-divider" />
      <div className="document-title"><span>正手高远球</span><span className="document-file" title={session?.video.name}>{session?.video.name || '未打开训练视频'}</span>{s.dirty && <span className="unsaved" title="有未保存的修改" />}</div>
      <div className="header-actions"><button aria-label="导入视频" title="导入视频" disabled={!!s.busy} onClick={importTrain}><Plus size={16} /><span>导入视频</span></button><button aria-label="保存复盘" disabled={!session || !!s.busy} onClick={() => void a.saveAction()} title="保存复盘 Ctrl+S"><Save size={15} /><span>保存</span></button><button aria-label="导出数据" title="导出数据" disabled={!session || active} onClick={a.exportReport}><ArrowDownToLine size={15} /><span>导出数据</span></button><button className="icon-button" aria-label="使用帮助" onClick={() => a.setGuide(true)}><CircleHelp size={17} /></button></div>
    </header>

    <div className={`workspace ${libraryOpen ? 'library-open' : 'library-closed'} ${inspectorOpen ? 'inspector-open' : 'inspector-closed'}`}>
      {libraryOpen && <aside className="media-library" aria-label="本机复盘记录">
        <div className="panel-heading"><h2>素材与复盘</h2><button className="icon-button" title="收起素材面板" aria-label="收起素材面板" onClick={() => setLibraryOpen(false)}><PanelLeftClose size={16} /></button></div>
        <div className="library-tools"><button className="import-button" disabled={!!s.busy} onClick={importTrain}><Upload size={15} />导入训练视频</button><input type="search" value={search} onChange={e => setSearch(e.target.value)} placeholder="查找记录…" aria-label="查找复盘记录" /></div>
        <div className="library-label"><span>本机记录</span><span>{s.sessions.length}</span></div>
        <div className="record-list">{records.map(record => <button className={`record ${session?.id === record.id ? 'selected' : ''}`} key={record.id} disabled={!!s.busy} onClick={() => void a.loadSession(record)} title={record.video.name}>
          <div className="record-preview"><video src={`${mediaUrl(record.id)}#t=0.05`} muted preload="metadata" /><span>{timeLabel(record.video.duration).split('.')[0]}</span></div>
          <span className="record-name">{record.video.name}</span><span className="record-meta">{new Date(record.created).toLocaleDateString('zh-CN')}<span>{record.last_job ? '已有分析任务' : '待分析'}</span></span>
        </button>)}{!records.length && <div className="library-empty"><FolderOpen size={25} /><p>{search ? '没有匹配的记录' : '还没有训练视频'}</p>{!search && <span>导入后保存在本机</span>}</div>}</div>
        <div className="library-bottom"><button onClick={() => a.setGuide(true)}><BookOpen size={15} />拍摄与复盘指南</button><span>视频保存在本机</span></div>
      </aside>}

      <main className="studio">
        <div className="viewer-toolbar"><div className="viewer-toolbar-left">{!libraryOpen && <button className="icon-button" title="展开素材面板" aria-label="展开素材面板" onClick={() => setLibraryOpen(true)}><PanelLeftOpen size={16} /></button>}<div className="view-switch" aria-label="视频视图"><button aria-pressed={!compare} onClick={() => setCompare(false)}>单画面</button><button aria-pressed={compare} onClick={() => setCompare(true)}>双画面对照</button></div></div>
          <div className="viewer-tools"><button aria-label="骨架叠加" className={s.skeleton ? 'selected-tool' : ''} aria-pressed={s.skeleton} title="骨架叠加 B" onClick={() => a.setSkeleton(v => !v)}><Activity size={15} /><span>骨架</span></button><button aria-label="框选人物" title="框选人物" disabled={!session || active} className={s.selecting ? 'selected-tool' : ''} aria-pressed={s.selecting} onClick={() => { r.video.current?.pause(); a.setSelecting(v => !v) }}><ScanLine size={15} /><span>框选人物</span></button><button className="icon-button" aria-label={inspectorOpen ? '收起检查器' : '展开检查器'} title={inspectorOpen ? '收起检查器' : '展开检查器'} onClick={() => setInspectorOpen(v => !v)}>{inspectorOpen ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}</button></div>
        </div>

        {(s.error || s.busy || (s.health && !s.health.model_ready)) && <div className={`workspace-notice ${s.error ? 'error' : ''}`} role={s.error ? 'alert' : 'status'}>{s.busy && !s.error && <LoaderCircle size={15} className="spin" />}<span>{s.error || s.busy || '姿态模型未安装，视频复盘仍可使用。请参照 README 安装模型。'}</span>{s.error && <button aria-label="关闭错误提示" onClick={() => a.setError('')}><X size={15} /></button>}</div>}

        <div className={`viewers ${compare ? 'comparison' : 'single'}`}>
          <section className="viewer"><header><span className="source-badge">A</span><h2>训练视频</h2><span className="video-properties">{session ? `${session.video.width} × ${session.video.height} · ${session.video.fps.toFixed(1)} fps` : '未载入'}</span></header>
            <Player videoRef={r.video} src={session ? mediaUrl(session.id) : undefined} info={session?.video} frames={validResult?.frames} time={s.time} skeleton={s.skeleton} roi={session?.roi} hand={session?.hand} selecting={s.selecting} onRoi={roi => { a.change({ roi }); a.setSelecting(false) }} onTime={a.updateTime} onPlaying={a.setPlaying} onUpload={importTrain} />
            {session && <FrameQuality quality={frameQuality} compact />}
          </section>
          <section className={`viewer reference-viewer ${compare ? '' : 'hidden-viewer'}`} aria-hidden={!compare}><header><span className="source-badge reference-badge">B</span><h2>示范视频</h2><button disabled={!session || !!s.busy} onClick={importReference}>{session?.reference ? '更换' : '导入'}</button></header>
            <Player key={`${session?.id}-${session?.reference?.version || session?.reference?.name}`} videoRef={r.reference} src={session?.reference ? `${mediaUrl(session.id, 'reference')}?v=${session.reference.version || ''}` : undefined} info={session?.reference || undefined} time={s.refTime} onTime={a.updateRefTime} onUpload={importReference} reference />
          </section>
        </div>

        {compare && session?.reference && <div className="reference-sync"><span className="sync-label"><Link2 size={14} />示范对齐</span><input type="range" aria-label="示范视频时间轴" min="0" max={session.reference.duration} step="0.001" value={s.refTime} onChange={e => { a.setSync(false); const t = Number(e.target.value); if (r.reference.current) r.reference.current.currentTime = t; a.updateRefTime(t) }} /><output>{timeLabel(s.refTime)}</output><button onClick={() => { a.change({ reference_anchor: Number(s.refTime.toFixed(3)) }); a.setSync(true); a.setToast('已按两段视频的关键时刻对齐') }} title={`已标记 ${timeLabel(session.reference_anchor)}`}>设为对应时刻</button></div>}

        <div className="transport-bar"><div className="timecode"><strong>{timeLabel(s.time)}</strong><span>/ {timeLabel(session?.video.duration || 0)}</span></div><div className="transport-buttons"><button disabled={!session} title="上一帧 ←" aria-label="上一帧" onClick={() => a.step(-1)}><SkipBack size={17} /></button><button className="play-button" disabled={!session} title="播放 / 暂停 Space" aria-label={s.playing ? '暂停' : '播放'} onClick={() => void a.togglePlay()}>{s.playing ? <Pause size={17} fill="currentColor" /> : <Play size={17} fill="currentColor" />}</button><button disabled={!session} title="下一帧 →" aria-label="下一帧" onClick={() => a.step(1)}><SkipForward size={17} /></button></div><div className="transport-options"><select aria-label="播放速度" value={s.speed} onChange={e => a.setSpeed(Number(e.target.value))}>{[.25, .5, 1].map(speed => <option key={speed} value={speed}>{speed}×</option>)}</select><button className={s.loop ? 'selected-tool' : ''} aria-pressed={s.loop} title="循环所选片段" aria-label="循环所选片段" onClick={() => a.setLoop(v => !v)}><RotateCcw size={16} /></button><button className={s.sync ? 'selected-tool' : ''} disabled={!session?.reference} aria-pressed={s.sync} title="同步示范视频" aria-label="同步示范视频" onClick={() => a.setSync(v => !v)}><Link2 size={16} /></button><button disabled={!session} aria-label="全屏训练视频" onClick={() => void r.video.current?.parentElement?.requestFullscreen().catch(() => a.setToast('当前浏览器不支持全屏'))}><Maximize size={16} /></button></div></div>

        <Timeline src={session ? mediaUrl(session.id) : undefined} duration={session?.video.duration || 0} time={s.time} clip={clip} disabled={!session || active || !!s.busy} onSeek={t => { r.video.current?.pause(); a.seek(t) }} onClip={next => { r.video.current?.pause(); a.change({ clip: next }) }} />
        <div className="mark-bar">{([['start', '起点', 'I'], ['anchor', '关键时刻', 'M'], ['end', '终点', 'O']] as const).map(([key, label, shortcut]) => <div className={`mark-control ${key}`} key={key}><button className="mark-button" disabled={!session || active || !!s.busy} title={`设为当前画面 ${shortcut}`} aria-label={`设置${label}`} onClick={() => a.mark(key)}><kbd>{shortcut}</kbd>{label}</button><button className="mark-value" disabled={!session} title={`跳转${label}`} aria-label={`跳转${label}`} onClick={() => clip && a.seek(clip[key])}>{timeLabel(clip?.[key] || 0)}</button></div>)}<span className="mark-note">手动标记</span></div>
      </main>

      {inspectorOpen && <aside className="inspector" aria-label="动作检查器">
        <div className="panel-heading"><h2>检查器</h2><button className="icon-button mobile-close" aria-label="关闭检查器" onClick={() => setInspectorOpen(false)}><X size={16} /></button><span>{s.dirty ? '未保存' : session ? '已保存' : '正手高远球'}</span></div>
        <div className="inspector-tabs" role="tablist" aria-label="检查器内容"><button role="tab" aria-selected={inspectorTab === 'measure'} aria-controls="measure-panel" id="measure-tab" onClick={() => setInspectorTab('measure')}>测量</button><button role="tab" aria-selected={inspectorTab === 'notes'} aria-controls="notes-panel" id="notes-tab" onClick={() => setInspectorTab('notes')}>笔记{session?.notes && <span className="note-indicator" />}</button></div>
        <div className="inspector-scroll">
          <div className="analysis-setup"><h3>分析设置</h3><div className="setting-row"><label htmlFor="hand">持拍手</label><select id="hand" disabled={!session || active || !!s.busy} value={session?.hand || 'right'} onChange={e => a.change({ hand: e.target.value as Session['hand'] })}><option value="right">右手</option><option value="left">左手</option></select></div><div className="setting-row"><label htmlFor="view">拍摄方向</label><select id="view" disabled={!session || active || !!s.busy} value={session?.view || 'side'} onChange={e => a.change({ view: e.target.value as Session['view'] })}><option value="side">侧面</option><option value="rear">斜后方</option><option value="other">其他</option></select></div>
            <div className="setting-row"><label htmlFor="pose-model">骨架识别</label><select id="pose-model" disabled={!session || active || !!s.busy} value={session?.pose_model ?? 'full'} onChange={e => a.change({ pose_model: e.target.value as Session['pose_model'] })}><option value="full">标准</option><option value="heavy" disabled={!s.health?.heavy_model_ready}>增强（较慢）</option></select></div>
            {session?.pose_model === 'heavy' && <p className="setup-hint">建议框选完整人物活动区域；增强识别仍需核对模糊、遮挡处。</p>}
            {session && session.roi.some((n, i) => n !== [0, 0, 1, 1][i]) && <div className="setting-row"><span>人物区域</span><button disabled={active} onClick={() => a.change({ roi: [0, 0, 1, 1] })}>重置框选</button></div>}
            <button className="primary analyse-button" disabled={!session || !!s.busy || active || !(session.pose_model === 'heavy' ? s.health?.heavy_model_ready : s.health?.model_ready)} onClick={() => void a.analyse()}>{active ? <LoaderCircle size={15} className="spin" /> : <Activity size={15} />}{active ? s.job?.status === 'queued' ? '等待分析' : `分析中 ${Math.round(s.job!.progress * 100)}%` : s.result ? '重新分析片段' : '分析所选片段'}</button>
            {active && <progress aria-label="分析进度" value={s.job?.progress} max={1} />}<p className="setup-hint">{clip ? `${(clip.end - clip.start).toFixed(2)} 秒片段` : '先选取一次完整挥拍'} · 本机运行</p>
          </div>

          <div role="tabpanel" id="measure-panel" aria-labelledby="measure-tab" hidden={inspectorTab !== 'measure'}>
            <FrameQuality quality={frameQuality} />
            <section className="measurement-section"><div className="section-heading"><h3>画面测量</h3><span>{validResult ? `${validResult.frame_count} 帧` : '等待分析'}</span></div>
              {s.result && !validResult && <p className="inline-warning">设置已变更，请重新分析以更新测量。</p>}
              <div className="measurement-row"><div><span>关键时刻肘角</span><small>持拍侧 · 二维夹角</small></div><button disabled={!validResult} onClick={() => validResult && a.seek(validResult.clip.anchor)} title="定位测量依据画面"><strong>{validResult?.metrics.anchor_elbow ?? '—'}</strong><span>°</span><Crosshair size={13} /></button></div>
              {anchorQuality && anchorQuality.kind !== 'observed' && <p className="anchor-quality-warning">关键时刻：{anchorQuality.detail}</p>}
              <div className="measurement-row"><div><span>手腕高度范围</span><small>按躯干长度归一化</small></div><strong>{validResult?.metrics.wrist_height_range ?? '—'}<small>×</small></strong></div>
              <div className="measurement-row compact"><span>起点 → 关键时刻</span><span className="mono">{validResult ? `${validResult.metrics.before_anchor.toFixed(2)} s` : '—'}</span></div>
              <div className="measurement-row compact"><span>关键时刻 → 终点</span><span className="mono">{validResult ? `${validResult.metrics.after_anchor.toFixed(2)} s` : '—'}</span></div>
            </section>
            <section className="curve-section"><Trace result={validResult} time={s.time} onSeek={a.seek} /></section>
            <section className="quality-section"><div className="section-heading"><h3>有效测量覆盖率</h3><span className="mono">{validResult ? `${Math.round(validResult.metrics.coverage * 100)}%` : '—'}</span></div><div className="coverage-track"><span style={{ width: `${(validResult?.metrics.coverage || 0) * 100}%` }} /></div><p>持拍侧肘角可测量的帧占比；新版结果已剔除形态异常和关节突跳。</p>{validResult && !validResult.metrics.quality_summary && <p className="inline-warning">旧版结果未执行异常筛查，请重新分析。</p>}{validResult?.metrics.warnings.map(warning => <p className="inline-warning" key={warning}>{warning}</p>)}</section>
            <section className="measurement-explanation"><p>当前测量来自二维画面。关键时刻由你标记，不自动认定为触球；缺失的关键点保留为空。</p></section>
          </div>

          <div role="tabpanel" id="notes-panel" aria-labelledby="notes-tab" hidden={inspectorTab !== 'notes'} className="notes-panel"><label htmlFor="review-notes">这次练习的观察</label><textarea id="review-notes" disabled={!session || !!s.busy} maxLength={4000} value={session?.notes || ''} onChange={e => a.change({ notes: e.target.value })} placeholder="记录问题、教练反馈，或下次练习要关注的细节。" /><div className="note-footer"><span>{session?.notes.length || 0} / 4000</span><button disabled={!session || !!s.busy} onClick={() => void a.saveAction()}><Save size={14} />保存笔记</button></div></div>
        </div>
        <div className="inspector-footer"><span>{validResult ? '姿态测量已完成' : '不提供动作规范评分'}</span><button onClick={() => a.setGuide(true)} aria-label="查看测量说明"><CircleHelp size={14} /></button></div>
      </aside>}
    </div>

    <footer className="status-bar"><span><i className={s.health ? 'status-ready' : 'status-offline'} />{s.health ? '本地服务已连接' : '等待本地服务'}{session && <span className="status-source">{session.video.fps.toFixed(1)} fps · {session.video.width} × {session.video.height}</span>}</span><span className="shortcut-hint"><kbd>Space</kbd> 播放 <kbd>←</kbd><kbd>→</kbd> 逐帧 <kbd>I</kbd><kbd>O</kbd> 选段 <kbd>M</kbd> 关键时刻</span><span>MotionAnalysis 0.2</span></footer>
    {s.toast && <div className="toast" role="status"><Check size={16} />{s.toast}</div>}
    {s.guide && <Guide onClose={() => a.setGuide(false)} />}
  </div>
}
