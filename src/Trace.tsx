import type { Result } from './types'

export default function Trace({ result, time, onSeek }: { result: Result | null; time: number; onSeek: (t: number) => void }) {
  const series = result?.metrics.series || [], start = result?.clip.start || 0, end = result?.clip.end || 1
  const x = (t: number) => 12 + (t - start) / (end - start) * 276
  let path = '', active = false
  series.forEach(s => { if (s.elbow === null) { active = false; return } path += `${active ? 'L' : 'M'}${x(s.t).toFixed(2)},${(98 - s.elbow / 180 * 80).toFixed(2)} `; active = true })
  return <div className="trace">
    <div className="trace-label"><span>持拍侧肘角</span><span>画面平面 · °</span></div>
    <svg viewBox="0 0 300 112" role="img" aria-label="肘角随时间变化曲线，点击可跳转到视频对应时刻"
      onClick={e => { if (!result) return; const r = e.currentTarget.getBoundingClientRect(); onSeek(start + Math.max(0, Math.min(1, ((e.clientX - r.left) / r.width * 300 - 12) / 276)) * (end - start)) }}>
      {[18, 58, 98].map(y => <line key={y} x1="12" y1={y} x2="288" y2={y} stroke="var(--border)" strokeDasharray="3 4" />)}
      {result ? <><path d={path} stroke="var(--accent)" fill="none" strokeWidth="1.5" />
        <line x1={x(result.clip.anchor)} x2={x(result.clip.anchor)} y1="12" y2="102" stroke="var(--amber)" strokeDasharray="4 3" />
        {time >= start && time <= end && <line x1={x(time)} x2={x(time)} y1="12" y2="102" stroke="var(--text)" />}</> : <text x="150" y="63" textAnchor="middle" fill="var(--muted)" fontSize="12">分析后显示测量曲线</text>}
    </svg>
    <div className="trace-label"><span>{result ? `${start.toFixed(2)} s` : '起点'}</span><span>{result ? `${end.toFixed(2)} s` : '终点'}</span></div>
  </div>
}
