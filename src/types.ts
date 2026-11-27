export type VideoInfo = { name: string; version?: string; duration: number; fps: number; width: number; height: number; frame_count: number }
export type Clip = { start: number; end: number; anchor: number }
export type Session = {
  id: string; created: string; video: VideoInfo; reference: VideoInfo | null;
  clip: Clip; hand: 'right' | 'left'; view: 'side' | 'rear' | 'other';
  roi: number[]; reference_anchor: number; notes: string; last_job: string | null
  pose_model?: 'full' | 'heavy'
}
export type Job = { id: string; status: 'queued' | 'running' | 'completed' | 'failed'; progress: number; error: string | null }
export type PoseFrame = { t: number; landmarks: number[][] | null;
  quality?: { excluded: boolean; issues: { code: string; detail: string }[]; checks: string[] } }
export type Result = {
  schema_version: number; job_id: string; model: string; metrics_version: string;
  created: string; clip: Clip; hand: string; roi: number[]; frame_count: number;
  frames: PoseFrame[];
  pose_model?: 'full' | 'heavy'; inference_mode?: string;
  metrics: {
    quality_summary?: { excluded_frames: number; shape_frames: number; jump_frames: number; temporal_checked_frames: number };
    coverage: number; anchor_elbow: number | null; anchor_sample_time: number | null;
    wrist_height_range: number | null; before_anchor: number; after_anchor: number;
    warnings: string[]; series: { t: number; elbow: number | null; wrist_height: number | null }[]
  }
}

export async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`/api${url}`, init)
  if (!response.ok) {
    const data = await response.json().catch(() => ({ detail: `请求失败 (${response.status})` }))
    throw new Error(typeof data.detail === 'string' ? data.detail : '参数无效，请检查片段范围与关键时刻。')
  }
  return response.json()
}
export const mediaUrl = (id: string, kind = 'video') => `/api/sessions/${id}/media/${kind}`
export const timeLabel = (t: number) => {
  const centiseconds = Math.round(Math.max(0, t) * 100)
  return `${Math.floor(centiseconds / 6000).toString().padStart(2, '0')}:${((centiseconds % 6000) / 100).toFixed(2).padStart(5, '0')}`
}
export const sameAnalysis = (session: Session, result: Result) =>
  JSON.stringify(session.clip) === JSON.stringify(result.clip) && session.hand === result.hand &&
  JSON.stringify(session.roi) === JSON.stringify(result.roi) && (session.pose_model ?? 'full') === (result.pose_model ?? 'full')
