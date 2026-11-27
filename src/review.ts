import type { Clip } from './types.ts'

/** Moving a mark far away also relocates its window, so long videos remain navigable. */
export function moveMark(clip: Clip, key: keyof Clip, time: number, duration: number): Clip {
  const t = Math.round(Math.max(0, Math.min(time, duration)) * 1000) / 1000
  let { start, end, anchor } = clip
  if (key === 'start') {
    start = Math.min(t, Math.max(0, duration - .25))
    if (end - start < .25 || end - start > 15) end = Math.min(duration, start + 6)
  } else if (key === 'end') {
    end = Math.max(.25, t)
    if (end - start < .25 || end - start > 15) start = Math.max(0, end - 6)
  } else {
    anchor = t
    if (anchor < start || anchor > end) {
      start = Math.max(0, Math.min(anchor - 3, duration - .25))
      end = Math.min(duration, Math.max(start + .25, anchor + 3))
    }
  }
  anchor = Math.max(start, Math.min(end, anchor))
  return { start: Number(start.toFixed(3)), end: Number(end.toFixed(3)), anchor: Number(anchor.toFixed(3)) }
}

export function referenceTime(time: number, anchor: number, referenceAnchor: number, duration: number) {
  const desired = time - anchor + referenceAnchor
  return { time: Math.max(0, Math.min(desired, Math.max(0, duration - .001))), within: desired >= 0 && desired < duration }
}
