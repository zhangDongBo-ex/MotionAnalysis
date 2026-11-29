import { Download, Film } from 'lucide-react'
import { reasonText, variantNames, type ExperimentSummaryData, type Variant } from './experiment'

const variants = Object.keys(variantNames) as Variant[]
const px = (value: number | null) => value === null ? '—' : value.toFixed(2)

export default function ExperimentSummary({ data, onSeek }: {
  data: ExperimentSummaryData; onSeek: (index: number, variant: Variant) => void;
}) {
  const reviewed = data.annotations.kind === 'human'
  const kindName = { human: '人工复核', draft: '复核草稿', ai: 'AI 参考' }[data.annotations.kind]
  const frameButtons = (indices: number[], variant: Variant) => indices.length
    ? <div className="summary-frame-list">{indices.map(index => <button key={index}
      aria-label={`查看 ${variantNames[variant]} 第 ${index} 帧`} onClick={() => onSeek(index, variant)}>#{index}</button>)}</div>
    : <span className="muted">无</span>

  return <main className="experiment-summary" aria-label="实验结果汇总">
    <div className="summary-heading"><div><h2>实验结果汇总</h2>
      <p>持拍右肘 · {kindName}{data.annotations.reviewer && ` · ${data.annotations.reviewer}`}
        {data.reviewed_at && ` · ${new Date(data.reviewed_at).toLocaleString('zh-CN', { hour12: false })}`}</p></div>
      <a className="summary-download" href={`/api/experiments/elbow-v5/summary?revision=${encodeURIComponent(data.reference_revision ?? data.run_sha256)}`}
        download><Download size={16} />导出汇总 JSON</a>
    </div>
    {!reviewed && <p className="summary-notice">当前为{kindName}，以下仅作预览；完成人工复核后会更新汇总。</p>}
    <div className="summary-cards">
      <div><span>人工确认</span><strong>{data.annotations.confirmed} / {data.annotations.total}<small> 帧</small></strong></div>
      <div><span>可定位参考点</span><strong>{data.reference_count}<small> / {data.frame_count} 帧</small></strong></div>
      <div><span>V5 可复核轨迹</span><strong>{data.variants.v5.available_frames}<small> / {data.frame_count} 帧</small></strong></div>
      <div><span>测量应用</span><strong className="summary-pending">待验证</strong></div>
    </div>
    <section><h2>三版定位偏差</h2><p>单位为原图像素。统计使用各版本可用轨迹上的已定位参考点；V5 不可用帧不计入距离统计。</p>
      <div className="summary-table-scroll"><table>
        <caption>到参考点的二维距离 · {data.video.width} × {data.video.height}</caption>
        <thead><tr><th>版本</th><th>对照帧数</th><th>平均距离</th><th>中位距离</th><th>最大距离</th><th>最大偏差帧</th><th>主观半径内</th></tr></thead>
        <tbody>{variants.map(variant => { const stats = data.variants[variant]; return <tr key={variant}>
          <th>{variantNames[variant]}</th><td>{stats.sample_count}</td><td>{px(stats.mean_px)}</td><td>{px(stats.median_px)}</td>
          <td>{px(stats.max_px)}</td><td>{stats.max_frame === null ? '—' : <button onClick={() => onSeek(stats.max_frame!, variant)}
            aria-label={`查看 ${variantNames[variant]} 最大偏差第 ${stats.max_frame} 帧`}><Film size={13} />#{stats.max_frame}</button>}</td>
          <td>{stats.uncertainty_sample_count ? `${stats.within_uncertainty_count} / ${stats.uncertainty_sample_count}` : '—'}</td>
        </tr> })}</tbody>
      </table></div>
      <p className="summary-caption">主观半径由标注者填写，不是统计置信区间。更小的距离表示更接近本次参考点；这些样本不足以证明其他视频上的准确率。</p>
    </section>
    <section><h2>相对基线的变化</h2><p>仅比较双方都有可用坐标的同一批参考帧。距离减少为“更近”，增加为“更远”；差值绝对值 ≤ {data.change_tolerance_px} px 记为持平。</p>
      <div className="summary-comparisons">{(['v4', 'v5'] as const).map(variant => {
        const comparison = data.variants[variant].comparison!
        return <article key={variant}><h3>{variantNames[variant]} 与原始基线</h3>
          <p>{comparison.paired_count} 帧配对 · 平均{comparison.mean_gain_px !== null && comparison.mean_gain_px < 0 ? '增加' : '减少'} {px(comparison.mean_gain_px === null ? null : Math.abs(comparison.mean_gain_px))} px</p>
          <dl>{([['更近', comparison.closer_frames], ['更远', comparison.further_frames], ['持平', comparison.unchanged_frames]] as [string, number[]][]).map(([name, indices]) =>
            <div key={name}><dt>{name} {indices.length} 帧</dt><dd>{frameButtons(indices, variant)}</dd></div>)}</dl>
        </article>
      })}</div>
    </section>
    <section><h2>V5 不可用区间</h2>
      {data.unavailable_ranges.length ? data.unavailable_ranges.map(range => <button className="summary-gap" key={range.first}
        onClick={() => onSeek(range.first, 'v5')}><Film size={16} /><span>第 {range.first}–{range.last} 帧 · {range.start.toFixed(3)}–{range.end.toFixed(3)} s
          <small>{reasonText(range.reasons)} · 点击回看</small></span></button>) : <p>当前片段没有被标记的不可用区间。</p>}
      <p className="summary-caption">区间时间相对于本片段，末端为下一帧或视频结束。轨迹可复核不代表已批准用于肘角或腕高测量。</p>
    </section>
    <section><h2>逐帧对照</h2>
      {data.frames.length ? <div className="summary-table-scroll"><table><caption>点击帧号返回视频；距离差为“基线 − 当前版本”，正值表示更近。</caption>
        <thead><tr><th>帧号</th><th>原视频时间</th><th>原始基线</th><th>V4</th><th>V5</th><th>V4 距离差</th><th>V5 距离差</th></tr></thead>
        <tbody>{data.frames.map(row => <tr key={row.index}><th><button onClick={() => onSeek(row.index, 'v5')}
          aria-label={`回看第 ${row.index} 帧`}>#{row.index}</button></th><td>{row.source_t.toFixed(3)} s</td>
          {variants.map(v => <td key={v}>{px(row.distance_px[v])}</td>)}
          {(['v4', 'v5'] as const).map(v => <td key={v}>{px(row.gain_px[v])}</td>)}
        </tr>)}</tbody></table></div> : <p>尚无可定位参考点。完成标注后可生成逐帧对照。</p>}
    </section>
  </main>
}
