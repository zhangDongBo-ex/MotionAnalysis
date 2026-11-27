import { AlertTriangle, ScanLine } from 'lucide-react'
import type { FrameQuality as Quality } from './poseQuality'
import { timeLabel } from './types'

export default function FrameQuality({ quality: q, compact = false }: { quality: Quality; compact?: boolean }) {
  const caution = ['boundary', 'low', 'missing', 'anomaly'].includes(q.kind)
  if (compact) return <div className={`frame-quality-strip quality-${q.kind}`} title={q.detail}>
    {caution ? <AlertTriangle size={14} /> : <ScanLine size={14} />}<strong>当前帧 · {q.label}</strong>
    <span>{q.kind === 'anomaly' ? '不参与肘角和腕高统计' : q.joints.map(j => `${j.name} ${j.label}`).join(' / ') || q.detail}</span>
  </div>
  return <section className={`frame-quality-panel quality-${q.kind}`} aria-label="当前帧质量">
    <div className="section-heading"><h3>当前帧质量</h3><span className="mono">{q.frameTime === null ? '—' : timeLabel(q.frameTime)}</span></div>
    <div className="frame-quality-state">{caution && <AlertTriangle size={14} />}<strong>{q.label}</strong></div>
    {q.joints.length > 0 && <div className="joint-quality-grid">{q.joints.map(j => <div key={j.name} className={j.low || j.outside || j.edge ? 'joint-caution' : ''}>
      <span>{j.name}</span><strong>{j.score === null ? '—' : j.score.toFixed(2)}</strong><small>{j.label}</small>
    </div>)}</div>}
    <p>{q.detail}</p>
    <div className="current-angle"><span>当前帧二维肘角</span><strong>{q.angle === null ? '—' : `${q.angle.toFixed(1)}°`}</strong></div>
    {q.kind === 'boundary' && q.angle !== null && <p className="inline-warning">边缘风险：该角度仅供人工核对。</p>}
    <small className="quality-method">置信阈值 0.60；边缘 2% 内提示风险。形态与突跳检查用于筛除可疑测量，不判定动作规范；置信值不是准确率。</small>
  </section>
}
