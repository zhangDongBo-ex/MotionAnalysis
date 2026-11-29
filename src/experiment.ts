import type { PoseFrame, VideoInfo } from './types.ts'

export type Variant = 'baseline' | 'v4' | 'v5'
export const variantNames: Record<Variant, string> = { baseline: '原始基线', v4: 'V4', v5: 'V5' }
export type ExperimentFrame = {
  index: number; t: number; source_t: number; variants: Record<Variant, number[][] | null>;
  review_valid: boolean; reasons: string[]; segment_id: number | null;
  measurement_approved: false; elbow: null; wrist_height: null;
}
export type ReferenceKind = 'ai' | 'draft' | 'human'
export type ExperimentReference = {
  index: number; xy: number[]; group: string; distance_px: Record<Variant, number | null>;
  kind?: ReferenceKind; uncertainty_px?: number; note?: string;
}
export type AnnotationPoint = {
  index: number; t: number; source_t: number; image_url: string;
  status: 'unreviewed' | 'visible' | 'occluded' | 'uncertain';
  xy: number[] | null; uncertainty_px: number | null; note: string; confirmed: boolean;
}
export type AnnotationState = {
  source_sha256: string; run_sha256: string; revision: string; width: number; height: number;
  joint_name: string; kind: ReferenceKind; reviewer: string; human_attestation: boolean; frames: AnnotationPoint[];
}
export type ExperimentSummaryData = {
  schema: string; experiment_id: string; source_sha256: string; run_sha256: string;
  reference_revision: string | null; reviewed_at: string | null;
  annotations: { kind: ReferenceKind; total: number; visible: number; confirmed: number; reviewer: string };
  video: VideoInfo; frame_count: number; reference_count: number; change_tolerance_px: number;
  variants: Record<Variant, {
    sample_count: number; mean_px: number | null; median_px: number | null; max_px: number | null;
    max_frame: number | null; available_frames: number; unavailable_frames: number;
    uncertainty_sample_count: number; within_uncertainty_count: number;
    comparison: null | { paired_count: number; mean_gain_px: number | null;
      closer_frames: number[]; further_frames: number[]; unchanged_frames: number[] };
  }>;
  frames: { index: number; t: number; source_t: number; xy: number[]; uncertainty_px: number | null;
    distance_px: Record<Variant, number | null>; gain_px: Record<'v4' | 'v5', number | null> }[];
  unavailable_ranges: { first: number; last: number; start: number; end: number; reasons: string[] }[];
  measurement_approved: false; production_promoted: false;
}
export type Experiment = {
  id: string; name: string; video: VideoInfo; media_url: string; frames: ExperimentFrame[];
  references: ExperimentReference[]; measurement_approved: false; production_promoted: false;
  source_sha256: string; run_sha256: string;
  provenance?: { kind: 'rebuilt'; created_at: string; source_url: string };
  keyframes?: { index: number; label: string }[];
  annotations?: { kind: ReferenceKind; total: number; visible: number; confirmed: number; reviewer: string };
  summary?: ExperimentSummaryData;
}
const reasons: Record<string, string> = {
  overexposed: '画面闪白 / 过曝', recovery_unconfirmed: '尚未连续确认骨架关联恢复',
  existing_quality_excluded: '已有骨架质量检查排除', pose_missing: '未检出完整姿态',
  time_gap: '采样时间不连续',
}
export const reasonText = (codes: string[]) => codes.map(c => reasons[c] || '姿态观测不可用').join('；')

// Select the frame whose exposure has started, never the nearest future frame.
export function frameIndexAt(frames: ExperimentFrame[], time: number) {
  let lo = 0, hi = frames.length - 1
  while (lo < hi) { const mid = Math.ceil((lo + hi) / 2); if (frames[mid].t <= time + .00001) lo = mid; else hi = mid - 1 }
  return lo
}
export function seekFrameTime(frame: ExperimentFrame, duration: number) {
  // Enter the exposure rather than seeking just before a rounded timestamp.
  return Math.min(duration - .001, frame.t + .001)
}
export function reviewPose(frame: ExperimentFrame, variant: Variant): PoseFrame {
  return { t: frame.t, landmarks: variant === 'v5' && !frame.review_valid ? null : frame.variants[variant] }
}
export function unavailableRanges(frames: ExperimentFrame[], duration: number) {
  const ranges: { start: number; end: number; first: number; last: number; reasons: string[] }[] = []
  for (let i = 0; i < frames.length; i++) {
    if (frames[i].review_valid) continue
    const first = i, codes = new Set<string>()
    while (i < frames.length && !frames[i].review_valid) { frames[i].reasons.forEach(c => codes.add(c)); i++ }
    ranges.push({ start: frames[first].t, end: frames[i]?.t ?? duration, first, last: i - 1, reasons: [...codes] })
    i--
  }
  return ranges
}
