export type MediaRead = {
  id: string
  ordinal: number
  mime_type: string
  width: number | null
  height: number | null
  status: string
}

export type DownloadPhase = 'pending' | 'running' | 'paused' | 'complete' | 'error' | 'missing'

export type RenameStatus = 'disabled' | 'waiting' | 'renamed' | 'failed'

export type SelectedFileItem = {
  file_index: number
  name: string
  relative_path: string
  file_size: number
  target_name?: string
}

export type RenamedFileItem = {
  file_id: string
  old_name: string
  new_name: string
  real_path: string
}

export type DownloadSummaryRead = {
  id: string
  xunlei_task_id: string
  archive_name: string
  target_path: string
  sub_file_index: string
  selected_files: SelectedFileItem[]
  total_bytes: number
  phase: DownloadPhase
  progress: number
  speed_bytes: number
  error_message: string
  updated_at: string
  rename_videos?: boolean
  rename_status?: RenameStatus
  renamed_files?: RenamedFileItem[]
  rename_error?: string
}

export type XunleiFileCategory = 'main_video' | 'promo_or_small_video' | 'junk'

export type XunleiResourceFileRead = {
  file_index: number
  name: string
  relative_path: string
  file_size: number
  ext: string
  category: XunleiFileCategory
  recommended: boolean
  reason: string
}

export type XunleiPreviewStats = {
  total_files: number
  main_video_count: number
  promo_video_count: number
  junk_count: number
  recommended_bytes: number
  total_bytes: number
}

export type XunleiPreviewRead = {
  content_id: string
  magnet_uri: string
  resolved: boolean
  fallback_reason: string
  root_name: string
  is_dir: boolean
  suggested_archive_name: string
  default_create_subfolder: boolean
  default_download_path: string
  free_bytes: number | null
  files: XunleiResourceFileRead[]
  stats: XunleiPreviewStats
  existing_download: DownloadSummaryRead | null
}

export type XunleiDownloadCreate = {
  archive_name: string
  create_subfolder: boolean
  selected_file_indexes: number[] | null
  allow_duplicate?: boolean
  rename_videos: boolean
  custom_file_names?: Record<number, string> | null
}

export type XunleiDownloadResult = {
  created: boolean
  deduplicated: boolean
  download: DownloadSummaryRead
  content: ContentRead
}

export type XunleiRenameRequest = {
  archive_name?: string
  custom_file_names?: Record<number, string> | null
}

export type XunleiRenameResult = {
  renamed: boolean
  rename_status: RenameStatus
  renamed_files: RenamedFileItem[]
  detail: string
  download: DownloadSummaryRead
  content: ContentRead
}

export type XunleiHealthRead = {
  configured: boolean
  url: string
  reachable: boolean
  logged_in: boolean
  runner_phase: string
  version: string
  default_download_path: string
  free_bytes: number | null
  limit_bytes: number | null
  usage_bytes: number | null
  active_tasks_count: number
  completed_tasks_count: number
  error_tasks_count: number
  detail: string
}

export type XunleiSyncResult = {
  synced_records: number
  matched_by_hash: number
  active_count: number
  completed_count: number
  error_count: number
  renamed_count?: number
}

export type DownloadFilter = 'any' | 'complete' | 'unwatched_complete' | 'active'

export type ContentRead = {
  id: string
  content_key: string
  title_clean: string
  source_url: string
  magnet_uri: string
  status: string
  current_label: number | null
  is_watched: boolean
  created_at: string
  labeled_at: string | null
  media: MediaRead[]
  probability: number | null
  prediction?: number | null
  decision_threshold: number | null
  model_version: string | null
  dataset_role: string
  download?: DownloadSummaryRead | null
}

export type ContentPage = {
  items: ContentRead[]
  next_cursor: string | null
}

export type LabelResultRead = ContentRead & {
  label_event_id: string
}

export type LabelCreate = {
  label: 0 | 1
  model_version: string | null
  probability_at_label: number | null
}

export type SessionRead = {
  username: string
}

export type LabelEventRead = {
  id: string
  content_id: string
  user_id: string | null
  label: -1 | 0 | 1
  source: string
  supersedes_event_id: string | null
  model_version: string | null
  probability_at_label: number | null
  created_at: string
}

export type JobRead = {
  id: string
  job_type: string
  status: string
  attempts: number
  last_error: string
  created_at: string
}

export type JobStats = {
  contents_total: number
  predictions_total: number
  scored_contents: number
  predict_pending: number
  predict_running: number
  predict_succeeded: number
  predict_failed: number
  active_model_version: string | null
}

export type NoiseFilterSummary = {
  enabled?: boolean
  suspected_count?: number
  removed_count?: number
  total_train_samples?: number
  suspected_rate?: number
  [k: string]: unknown
}

export type ModelMetrics = {
  loss?: number | null
  val_loss?: number | null
  log_loss?: number | null
  pr_auc?: number | null
  roc_auc?: number | null
  precision?: number | null
  recall?: number | null
  f1?: number | null
  ece?: number | null
  brier?: number | null
  brier_score?: number | null
  calibration_bias?: number | null
  format_version?: number | null
  dynamic_high_loss_count?: number | null
  validation_error_count?: number | null
  external_test_error_count?: number | null
  validation?: Record<string, unknown>
  external_test?: Record<string, unknown>
  noise_filter?: NoiseFilterSummary
  artifact_files?: string[]
  [k: string]: unknown
}

export type ModelRead = {
  id: string
  version: string
  status: string
  checkpoint_path: string
  decision_threshold: number
  temperature: number
  calibration_bias: number
  format_version?: number | null
  artifact_files?: string[]
  metrics: ModelMetrics
  data_manifest_hash: string
  created_at: string
  activated_at: string | null
}

export type TrainingSnapshotRead = {
  id: string
  status: string
  label_cutoff_at: string
  sample_count: number
  positive_count: number
  negative_count: number
  manifest_hash: string
  created_at: string
  split_summary?: Record<string, number>
}

export type TrainingStatusRead = {
  labels_since_last_snapshot: number
  threshold: number
  ready_for_snapshot: boolean
  latest_snapshot: TrainingSnapshotRead | null
}

export type CandidateComparison = {
  candidate: ModelRead
  active: ModelRead | null
  warnings: string[]
  hard_blocks: string[]
}

export type OnlinePredictResult = {
  probability: number
  prediction: number
  label: string
  confidence: number
  decision_threshold: number
  temperature: number
  calibration_bias: number
  model_version: string
}

export type RequeueResult = {
  queued: number
  skipped: number
  pending_jobs: number
  model_version: string
}

export type ApiError = {
  detail?: string | Array<{ msg?: string }>
}
