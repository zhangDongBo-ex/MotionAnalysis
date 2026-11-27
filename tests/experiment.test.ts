import assert from 'node:assert/strict'
import test from 'node:test'
import { frameIndexAt, reviewPose, seekFrameTime, unavailableRanges, type ExperimentFrame } from '../src/experiment.ts'

const frames = [0, .03333, .06667, .1, .13333].map((t, index): ExperimentFrame => ({
  index, t, source_t: 17.1 + t, variants: { baseline: [[.1, .2]], v4: [[.3, .4]], v5: [[.5, .6]] },
  review_valid: index < 2 || index === 4, reasons: index === 2 ? ['overexposed'] : index === 3 ? ['recovery_unconfirmed'] : [],
  segment_id: index < 2 ? 0 : index === 4 ? 1 : null, measurement_approved: false, elbow: null, wrist_height: null,
}))
test('does not borrow the next exposure or reconnect an invalid boundary', () => {
  assert.equal(frameIndexAt(frames, .06), 1)
  assert.equal(frameIndexAt(frames, .067), 2)
  assert.equal(frameIndexAt(frames, .131), 3)
  assert.equal(frameIndexAt(frames, .134), 4)
  assert.equal(reviewPose(frames[2], 'v5').landmarks, null)
  assert.equal(reviewPose(frames[3], 'v5').landmarks, null)
  assert.deepEqual(reviewPose(frames[4], 'v5').landmarks, [[.5, .6]])
})
test('switching to archive retains coordinates, timestamp and low confidence data', () => {
  const snapshot = JSON.stringify(frames)
  for (const variant of ['baseline', 'v4', 'v5'] as const) assert.equal(reviewPose(frames[2], variant).t, .06667)
  assert.deepEqual(reviewPose(frames[2], 'v4').landmarks, [[.3, .4]])
  assert.equal(JSON.stringify(frames), snapshot)
})
test('exact jumps enter the requested exposure including rounded timestamps', () => {
  for (const frame of frames) {
    const time = seekFrameTime(frame, 5 / 30)
    assert.equal(Math.floor(time * 30), frame.index)
    assert.equal(frameIndexAt(frames, time), frame.index)
  }
})
test('gap intervals end at recovery, and trailing gaps extend to video end', () => {
  assert.deepEqual(unavailableRanges(frames, 5 / 30), [{ start: .06667, end: .13333, first: 2, last: 3, reasons: ['overexposed', 'recovery_unconfirmed'] }])
  assert.equal(unavailableRanges(frames.slice(0, 4), .13333)[0].end, .13333)
  assert.deepEqual(unavailableRanges([], 0), [])
})
