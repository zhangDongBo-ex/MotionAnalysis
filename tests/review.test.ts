import { test } from 'node:test'
import assert from 'node:assert/strict'
import { moveMark, referenceTime } from '../src/review.ts'
import { timeLabel } from '../src/types.ts'

test('select a late stroke directly, without inching a 15 second window forward', () => {
  const next = moveMark({ start: 0, end: 6, anchor: 3 }, 'start', 70, 120)
  assert.deepEqual(next, { start: 70, end: 76, anchor: 70 })
})
test('mark at the end of a video always preserves a usable interval', () => {
  const next = moveMark({ start: 0, end: 6, anchor: 3 }, 'start', 120, 120)
  assert.equal(next.end - next.start, .25)
  assert.ok(next.anchor >= next.start && next.anchor <= next.end)
})
test('anchor outside a window moves that window around the selected action', () => {
  assert.deepEqual(moveMark({ start: 0, end: 6, anchor: 3 }, 'anchor', 50, 120), { start: 47, end: 53, anchor: 50 })
})
test('synchronization preserves real time offset and clamps outside reference', () => {
  assert.deepEqual(referenceTime(3, 2, 5, 10), { time: 6, within: true })
  assert.deepEqual(referenceTime(0, 3, 1, 10), { time: 0, within: false })
  assert.equal(referenceTime(20, 3, 1, 10).within, false)
})
test('time label carries rounded seconds into minutes', () => {
  assert.equal(timeLabel(59.999), '01:00.00')
})
