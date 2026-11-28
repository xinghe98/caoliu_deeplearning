from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
from typing import Any, Literal
import zipfile

from pydantic import BaseModel, ConfigDict, Field, model_validator


@lru_cache(maxsize=256)
def _cached_snapshot_split_summary(archive_path: str, mtime_ns: int) -> dict[str, int]:
    del mtime_ns
    try:
        with zipfile.ZipFile(archive_path, 'r') as archive:
            if 'config.json' not in archive.namelist():
                return {}
            payload = json.loads(archive.read('config.json').decode('utf-8'))
        raw = payload.get('split_summary') if isinstance(payload, dict) else None
        if not isinstance(raw, dict):
            return {}
        return {
            str(key): int(value)
            for key, value in raw.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }
    except Exception:
        return {}


def _read_snapshot_split_summary(archive_path: str | None) -> dict[str, int]:
    if not archive_path:
        return {}
    try:
        path = Path(archive_path)
        if not path.is_file():
            return {}
        return dict(_cached_snapshot_split_summary(str(path), path.stat().st_mtime_ns))
    except Exception:
        return {}


class MediaInput(BaseModel):
    source_path: str
    ordinal: int = Field(ge=1, le=5)


class IngestContent(BaseModel):
    content_key: str | None = Field(default=None, min_length=4, max_length=128)
    content_group_id: str | None = None
    source: str = 'crawler'
    source_url: str = ''
    title_raw: str = ''
    title_clean: str = ''
    magnet_uri: str = ''
    info_hash: str = ''
    media: list[MediaInput] = Field(min_length=1, max_length=5)


class MediaRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    ordinal: int
    mime_type: str
    width: int | None
    height: int | None
    status: str


RenameStatusLiteral = Literal['disabled', 'waiting', 'renamed', 'failed']


class SelectedFileItem(BaseModel):
    file_index: int
    name: str
    relative_path: str = ''
    file_size: int = 0
    target_name: str = ''


class RenamedFileItem(BaseModel):
    file_id: str = ''
    old_name: str
    new_name: str
    real_path: str = ''


class DownloadSummaryRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    xunlei_task_id: str
    archive_name: str
    target_path: str
    sub_file_index: str
    selected_files: list[SelectedFileItem] = Field(default_factory=list)
    total_bytes: int = 0
    phase: Literal['pending', 'running', 'paused', 'complete', 'error', 'missing']
    progress: int = 0
    speed_bytes: int = 0
    error_message: str = ''
    rename_videos: bool = True
    rename_status: RenameStatusLiteral = 'waiting'
    renamed_files: list[RenamedFileItem] = Field(default_factory=list)
    rename_error: str = ''
    updated_at: datetime


class ContentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    content_key: str
    title_clean: str
    source_url: str
    magnet_uri: str
    status: str
    current_label: int | None
    is_watched: bool = False
    created_at: datetime
    labeled_at: datetime | None = None
    media: list[MediaRead] = []
    probability: float | None = None
    decision_threshold: float | None = None
    prediction: int | None = None
    model_version: str | None = None
    dataset_role: str = 'production'
    download: DownloadSummaryRead | None = None


class IngestResult(BaseModel):
    content_id: str
    created: bool
    duplicate: bool
    prediction_job_id: str | None = None
    content: ContentRead


class LabelCreate(BaseModel):
    label: Literal[0, 1]
    model_version: str | None = None
    probability_at_label: float | None = Field(default=None, ge=0, le=1)


class LabelResultRead(ContentRead):
    label_event_id: str


class LabelEventRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    content_id: str
    user_id: str | None
    label: int
    source: str
    supersedes_event_id: str | None
    model_version: str | None
    probability_at_label: float | None
    created_at: datetime


class EventCreate(BaseModel):
    event_type: Literal['view', 'skip', 'watched', 'open_source', 'copy_magnet', 'open_magnet', 'push_xunlei']


class WatchedUpdate(BaseModel):
    watched: bool


class JobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    job_type: str
    status: str
    attempts: int
    last_error: str
    created_at: datetime


class JobStatsRead(BaseModel):
    contents_total: int
    predictions_total: int
    scored_contents: int
    predict_pending: int
    predict_running: int
    predict_succeeded: int
    predict_failed: int
    active_model_version: str | None = None


class ModelRegister(BaseModel):
    version: str = Field(min_length=1, max_length=64)
    checkpoint_path: str
    decision_threshold: float = Field(default=0.5, ge=0, le=1)
    temperature: float = Field(default=1.0, gt=0, le=20)
    calibration_bias: float = Field(default=0.0, ge=-20, le=20)
    metrics: dict = Field(default_factory=dict)
    data_manifest_hash: str = ''


class ModelRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    version: str
    status: str
    checkpoint_path: str
    decision_threshold: float
    temperature: float
    calibration_bias: float = 0.0
    format_version: int | None = None
    artifact_files: list[str] = Field(default_factory=list)
    metrics: dict
    data_manifest_hash: str = ''
    created_at: datetime
    activated_at: datetime | None

    @model_validator(mode='before')
    @classmethod
    def _populate_v3_fields(cls, data: Any) -> Any:
        if isinstance(data, BaseModel):
            return data
        from . import candidates as _candidates

        if isinstance(data, Mapping):
            raw = dict(data)
            metrics = raw.get('metrics') if isinstance(raw.get('metrics'), Mapping) else {}
            checkpoint_path = str(raw.get('checkpoint_path') or '')
            explicit_bias = raw.get('calibration_bias')
            explicit_fv = raw.get('format_version')
            explicit_artifacts = raw.get('artifact_files')
        else:
            metrics_attr = getattr(data, 'metrics', None)
            metrics = metrics_attr if isinstance(metrics_attr, Mapping) else {}
            checkpoint_path = str(getattr(data, 'checkpoint_path', '') or '')
            explicit_bias = getattr(data, 'calibration_bias', None)
            explicit_fv = getattr(data, 'format_version', None)
            explicit_artifacts = getattr(data, 'artifact_files', None)
            raw = {
                'id': getattr(data, 'id'),
                'version': getattr(data, 'version'),
                'status': getattr(data, 'status'),
                'checkpoint_path': checkpoint_path,
                'decision_threshold': getattr(data, 'decision_threshold'),
                'temperature': getattr(data, 'temperature'),
                'metrics': dict(metrics),
                'data_manifest_hash': getattr(data, 'data_manifest_hash', '') or '',
                'created_at': getattr(data, 'created_at'),
                'activated_at': getattr(data, 'activated_at', None),
            }

        if explicit_bias is not None:
            raw['calibration_bias'] = float(explicit_bias)
        else:
            metric_bias = metrics.get('calibration_bias')
            raw['calibration_bias'] = float(metric_bias) if metric_bias is not None else 0.0

        if explicit_fv is not None:
            raw['format_version'] = int(explicit_fv)
        elif metrics.get('format_version') is not None:
            raw['format_version'] = int(metrics['format_version'])
        else:
            raw['format_version'] = None

        list_fn = getattr(_candidates, 'list_model_artifacts', None)
        disk_artifacts = list_fn(checkpoint_path) if callable(list_fn) and checkpoint_path else []
        metrics_artifacts = metrics.get('artifact_files')
        merged: list[str] = []
        for source in (explicit_artifacts, disk_artifacts, metrics_artifacts):
            if isinstance(source, (list, tuple)):
                for name in source:
                    if isinstance(name, str) and name and name not in merged:
                        merged.append(name)
        raw['artifact_files'] = merged
        return raw


class SetupAdmin(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r'^[A-Za-z0-9_-]+$')
    password: str = Field(min_length=12, max_length=256)


class LoginRequest(BaseModel):
    username: str
    password: str


class SessionRead(BaseModel):
    username: str


class TrainingSnapshotCreate(BaseModel):
    include_external: bool = False


class TrainingSnapshotRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: str
    status: str
    label_cutoff_at: datetime
    sample_count: int
    positive_count: int
    negative_count: int
    manifest_hash: str
    created_at: datetime
    split_summary: dict[str, int] = Field(default_factory=dict)

    @model_validator(mode='before')
    @classmethod
    def _populate_split_summary(cls, data: Any) -> Any:
        if isinstance(data, BaseModel):
            return data
        if isinstance(data, Mapping):
            raw = dict(data)
            if raw.get('split_summary') is None:
                raw['split_summary'] = _read_snapshot_split_summary(raw.get('archive_path'))
            return raw
        explicit_summary = getattr(data, 'split_summary', None)
        archive_path = getattr(data, 'archive_path', '') or ''
        return {
            'id': getattr(data, 'id'),
            'status': getattr(data, 'status'),
            'label_cutoff_at': getattr(data, 'label_cutoff_at'),
            'sample_count': getattr(data, 'sample_count'),
            'positive_count': getattr(data, 'positive_count'),
            'negative_count': getattr(data, 'negative_count'),
            'manifest_hash': getattr(data, 'manifest_hash'),
            'created_at': getattr(data, 'created_at'),
            'split_summary': (
                dict(explicit_summary)
                if isinstance(explicit_summary, Mapping)
                else _read_snapshot_split_summary(archive_path)
            ),
        }


class RequeueRequest(BaseModel):
    only_missing: bool = True
    limit: int | None = Field(default=None, ge=1, le=10000)


class RequeueResult(BaseModel):
    queued: int
    skipped: int
    pending_jobs: int
    model_version: str


class OnlinePredictResult(BaseModel):
    probability: float
    prediction: int
    label: str
    confidence: float
    decision_threshold: float
    temperature: float
    calibration_bias: float
    model_version: str


class TrainingStatusRead(BaseModel):
    labels_since_last_snapshot: int
    threshold: int
    ready_for_snapshot: bool
    latest_snapshot: TrainingSnapshotRead | None


class CandidateComparison(BaseModel):
    candidate: ModelRead
    active: ModelRead | None
    warnings: list[str]
    hard_blocks: list[str] = []


class CursorPage(BaseModel):
    items: list[Any]
    next_cursor: str | None = None


class ContentPage(BaseModel):
    items: list[ContentRead]
    next_cursor: str | None = None


class XunleiResourceFileRead(BaseModel):
    file_index: int
    name: str
    relative_path: str
    file_size: int
    ext: str
    category: Literal['main_video', 'promo_or_small_video', 'junk']
    recommended: bool
    reason: str = ''


class XunleiPreviewStats(BaseModel):
    total_files: int = 0
    main_video_count: int = 0
    promo_video_count: int = 0
    junk_count: int = 0
    recommended_bytes: int = 0
    total_bytes: int = 0


class XunleiPreviewRead(BaseModel):
    content_id: str
    magnet_uri: str
    resolved: bool
    fallback_reason: str = ''
    root_name: str = ''
    is_dir: bool = False
    suggested_archive_name: str
    default_create_subfolder: bool
    default_download_path: str = ''
    free_bytes: int | None = None
    files: list[XunleiResourceFileRead] = Field(default_factory=list)
    stats: XunleiPreviewStats = Field(default_factory=XunleiPreviewStats)
    existing_download: DownloadSummaryRead | None = None


class XunleiDownloadCreate(BaseModel):
    archive_name: str = Field(default='', max_length=180)
    create_subfolder: bool = True
    rename_videos: bool = True
    custom_file_names: dict[int, str] | None = None
    selected_file_indexes: list[int] | None = None
    allow_duplicate: bool = False


class XunleiDownloadResult(BaseModel):
    created: bool
    deduplicated: bool = False
    download: DownloadSummaryRead
    content: ContentRead


class XunleiRenameRequest(BaseModel):
    archive_name: str = Field(default='', max_length=180)
    custom_file_names: dict[int, str] | None = None


class XunleiRenameResult(BaseModel):
    renamed: bool
    rename_status: RenameStatusLiteral
    renamed_files: list[RenamedFileItem] = Field(default_factory=list)
    detail: str = ''
    download: DownloadSummaryRead
    content: ContentRead


class XunleiHealthRead(BaseModel):
    configured: bool
    url: str
    reachable: bool
    logged_in: bool
    runner_phase: str = ''
    version: str = ''
    default_download_path: str = ''
    free_bytes: int | None = None
    limit_bytes: int | None = None
    usage_bytes: int | None = None
    active_tasks_count: int = 0
    completed_tasks_count: int = 0
    error_tasks_count: int = 0
    detail: str = ''


class XunleiSyncResult(BaseModel):
    synced_records: int
    matched_by_hash: int
    active_count: int
    completed_count: int
    error_count: int
    renamed_count: int = 0
