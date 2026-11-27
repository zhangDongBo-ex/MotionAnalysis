import type { PoseFrame, Result } from './types.ts'

export const JOINT_THRESHOLD = .6
export const EDGE_MARGIN = .02
export type JointQuality = { name: string; score: number | null; low: boolean; outside: boolean; edge: boolean; label: string }
export type FrameQuality = {
  kind: 'unanalysed' | 'unsampled' | 'missing' | 'low' | 'boundary' | 'anomaly' | 'observed';
  label: string; detail: string; joints: JointQuality[]; frameTime: number | null; angle: number | null;
}

/** Use the same sampled frame for the skeleton, quality and current-frame measurement. */
export function nearestFrame(frames: PoseFrame[], time: number) {
  if (!frames.length || time < frames[0].t - .08 || time > frames.at(-1)!.t + .08) return null
  let lo = 0, hi = frames.length - 1
  while (lo < hi) { const mid = (lo + hi) >> 1; if (frames[mid].t < time) lo = mid + 1; else hi = mid }
  const previous = frames[Math.max(0, lo - 1)]
  const frame = Math.abs(previous.t - time) < Math.abs(frames[lo].t - time) ? previous : frames[lo]
  return Math.abs(frame.t - time) <= .1 ? frame : null
}

export function assessFrame(frame: PoseFrame | null, hand: string, roi = [0, 0, 1, 1]): FrameQuality {
  const empty = { joints: [], frameTime: frame?.t ?? null, angle: null }
  if (!frame) return { ...empty, kind: 'unsampled', label: '此处无分析帧', detail: '当前时间没有对应分析样本，请回到已分析片段。' }
  if (!frame.landmarks) return { ...empty, kind: 'missing', label: '未检出人体', detail: '本帧没有人体关键点，无法测量持拍臂。' }
  const joints = (hand === 'left' ? [11, 13, 15] : [12, 14, 16]).map((index, i): JointQuality => {
    const p = frame.landmarks![index], name = ['肩', '肘', '腕'][i]
    const finite = p && [p[0], p[1], p[3]].every(Number.isFinite)
    if (!finite) return { name, score: null, low: true, outside: false, edge: false, label: '缺失' }
    const outside = p[0] < roi[0] || p[0] > roi[2] || p[1] < roi[1] || p[1] > roi[3]
    const edge = !outside && Math.min((p[0] - roi[0]) / (roi[2] - roi[0]), (roi[2] - p[0]) / (roi[2] - roi[0]),
      (p[1] - roi[1]) / (roi[3] - roi[1]), (roi[3] - p[1]) / (roi[3] - roi[1])) <= EDGE_MARGIN
    const low = p[3] < JOINT_THRESHOLD
    return { name, score: p[3], low, outside, edge, label: outside ? '区域外' : low ? '低置信' : edge ? '近边缘' : '达阈值' }
  })
  const low = joints.filter(j => j.low), boundary = joints.filter(j => j.outside || j.edge)
  if (frame.quality?.excluded) return { ...empty, joints, kind: 'anomaly',
    label: frame.quality.issues.some(i => i.code === 'joint_jump') ? '关节突跳 · 已排除' : '骨架形态异常 · 已排除',
    detail: `${frame.quality.issues.map(i => i.detail).join(' ')} 本帧不参与肘角和腕高统计；骨架保留供人工复核。` }
  const region = roi.some((n, i) => n !== [0, 0, 1, 1][i]) ? '框选区域' : '画面'
  const messages = []
  if (low.length) messages.push(`${low.map(j => j.name).join('、')}置信不足，可能遮挡或模糊；本帧不显示肘角。`)
  if (boundary.length) messages.push(`${boundary.map(j => j.name).join('、')}靠近或超出${region}边缘，角度需人工核对。`)
  const kind = low.length ? 'low' : boundary.length ? 'boundary' : 'observed'
  return { ...empty, joints, kind, label: kind === 'low' ? '持拍臂观测不足' : kind === 'boundary' ? '边缘风险' : '三关节达到阈值',
    detail: (messages.join(' ') || '肩、肘、腕达到显示阈值，仍需对照原画；不代表位置准确或动作规范。') +
      (!frame.quality ? ' 旧版结果未检查骨架异常，请重新分析。' :
        !frame.quality.checks.includes('temporal') ? ' 本帧缺少可用的前后帧，未完成突跳检查。' : '') }
}

export function qualityAt(result: Result | null, time: number): FrameQuality {
  if (!result) return { kind: 'unanalysed', label: '等待有效分析', detail: '分析片段后显示逐帧质量；设置变更后需重新分析。', joints: [], frameTime: null, angle: null }
  const frame = nearestFrame(result.frames, time)
  const quality = assessFrame(frame, result.hand, result.roi)
  const measured = frame ? result.metrics.series.find(s => Math.abs(s.t - frame.t) < .00001)?.elbow ?? null : null
  return { ...quality, angle: quality.kind === 'anomaly' || quality.kind === 'low' || quality.joints.some(j => j.outside) ? null : measured }
}
