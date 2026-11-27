import { test } from 'node:test'
import assert from 'node:assert/strict'
import { assessFrame, nearestFrame, qualityAt } from '../src/poseQuality.ts'
import { sameAnalysis, type PoseFrame, type Result, type Session } from '../src/types.ts'

const frame = (t = 1): PoseFrame => ({ t, landmarks: Array.from({ length: 33 }, () => [.5, .5, 0, .9]) })
const resultWith = (frames: PoseFrame[]): Result => ({
  schema_version: 1, job_id: 'test', model: 'test', metrics_version: 'test', created: '',
  clip: { start: 1, end: 2, anchor: 1 }, hand: 'right', roi: [0, 0, 1, 1], frame_count: frames.length, frames,
  metrics: { coverage: 1, anchor_elbow: 120, anchor_sample_time: 1, wrist_height_range: null,
    before_anchor: 0, after_anchor: 1, warnings: [], series: frames.map(f => ({ t: f.t, elbow: 120, wrist_height: null })) }
})

test('no analysis, unsampled time and failed detection remain distinct', () => {
  assert.equal(qualityAt(null, 1).kind, 'unanalysed')
  assert.equal(qualityAt(resultWith([frame(1)]), 2).kind, 'unsampled')
  assert.equal(qualityAt(resultWith([{ t: 1, landmarks: null }]), 1).kind, 'missing')
})
test('nearest sample never borrows a distant detection across a gap', () => {
  assert.equal(nearestFrame([frame(1), frame(2)], 1.5), null)
  const frames = [frame(1), { t: 1.04, landmarks: null }]
  assert.equal(qualityAt(resultWith(frames), 1.04).kind, 'missing')
  assert.equal(qualityAt(resultWith(frames), 1).angle, 120)
})
test('high-confidence wrist at the image edge still raises a warning', () => {
  const f = frame(); f.landmarks![16][1] = .008
  const q = qualityAt(resultWith([f]), 1)
  assert.equal(q.kind, 'boundary'); assert.equal(q.joints[2].label, '近边缘')
  assert.equal(q.angle, 120) // keep a flagged observation, not an accuracy claim
})
test('out-of-frame high-confidence wrist is flagged and current angle withheld', () => {
  const f = frame(); f.landmarks![16][1] = -.03
  const q = qualityAt(resultWith([f]), 1)
  assert.equal(q.kind, 'boundary'); assert.equal(q.joints[2].outside, true); assert.equal(q.angle, null)
})
test('left-handed measurement ignores the right arm and uses exact confidence threshold', () => {
  const f = frame(); f.landmarks![14][3] = .1; f.landmarks![13][3] = .6
  assert.equal(assessFrame(f, 'left').kind, 'observed')
  assert.equal(assessFrame(f, 'right').kind, 'low')
  f.landmarks![13][3] = .599
  assert.equal(assessFrame(f, 'left').kind, 'low')
})
test('ROI boundary warning is relative to the inference crop, not only the source image', () => {
  const f = frame(); f.landmarks![16][0] = .455
  const q = assessFrame(f, 'right', [.45, 0, 1, 1])
  assert.equal(q.kind, 'boundary'); assert.match(q.detail, /框选区域/)
})
test('low confidence and edge risk are both preserved; invalid points never look observed', () => {
  const f = frame(); f.landmarks![16] = [.5, .001, 0, .2]
  const q = qualityAt(resultWith([f]), 1)
  assert.equal(q.kind, 'low'); assert.equal(q.angle, null); assert.match(q.detail, /边缘/)
  f.landmarks![14][0] = NaN
  assert.equal(assessFrame(f, 'right').joints[1].label, '缺失')
})

test('backend shape and jump exclusions override high confidence and cached angle', () => {
  for (const code of ['shape_scale', 'joint_jump']) {
    const f = frame()
    f.quality = { excluded: true, checks: ['shape'], issues: [{ code, detail: '测试异常' }] }
    const q = qualityAt(resultWith([f]), 1)
    assert.equal(q.kind, 'anomaly'); assert.equal(q.angle, null)
    assert.match(q.label, /已排除/); assert.match(q.detail, /不参与肘角和腕高统计/)
    assert.equal(q.joints[2].low, false)
  }
})

test('legacy results and incomplete temporal checks are disclosed', () => {
  const f = frame()
  assert.match(qualityAt(resultWith([f]), 1).detail, /旧版结果/)
  f.quality = { excluded: false, issues: [], checks: ['shape'] }
  assert.match(qualityAt(resultWith([f]), 1).detail, /未完成突跳检查/)
})

test('switching the pose model invalidates measurements; legacy records default to full', () => {
  const r = resultWith([frame()])
  const session = { clip: r.clip, hand: r.hand, roi: r.roi } as Session
  assert.equal(sameAnalysis(session, r), true)
  assert.equal(sameAnalysis({ ...session, pose_model: 'heavy' }, r), false)
  assert.equal(sameAnalysis({ ...session, pose_model: 'heavy' }, { ...r, pose_model: 'heavy' }), true)
})
