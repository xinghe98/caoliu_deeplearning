from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import HTTPException
from sqlalchemy import exists, func, select
from sqlalchemy.orm import Session

from .config import Settings, get_settings
from .domain.keys import (
    extract_info_hash_from_magnet,
    normalize_info_hash,
    validate_magnet_uri,
)
from .domain.xunlei_selector import (
    INCOMPLETE_EXTENSIONS,
    NON_VIDEO_AUX_EXTENSIONS,
    VIDEO_EXTENSIONS,
    _dedupe_filename,
    _strip_any_known_video_or_trailing_ext,
    build_leaf_video_names,
    build_target_video_names,
    compress_sub_file_indices,
    flatten_xunlei_resources,
    inspect_xunlei_root,
    is_video_resource,
    sanitize_archive_name,
    strip_video_extension,
)
from .models import ContentItem, ViewEvent, XunleiDownload, utcnow
from .schemas import (
    DownloadSummaryRead,
    RenamedFileItem,
    XunleiDownloadCreate,
    XunleiDownloadResult,
    XunleiHealthRead,
    XunleiPreviewRead,
    XunleiPreviewStats,
    XunleiRenameRequest,
    XunleiRenameResult,
    XunleiResourceFileRead,
    XunleiSyncResult,
)
from .services import (
    active_model_version,
    content_query,
    content_read,
    labeled_at_map,
    watched_content_ids,
)
from .xunlei_client import (
    XunleiAPIError,
    XunleiAuthError,
    XunleiClient,
    XunleiConfigurationError,
    XunleiConnectionError,
    XunleiError,
    XunleiRateLimitError,
    XunleiRunnerInfo,
    map_xunlei_phase,
)

_PHASE_PRIORITY: dict[str, int] = {
    'complete': 4,
    'running': 3,
    'pending': 2,
    'paused': 1,
    'error': 0,
}


def build_xunlei_client(settings: Settings | None = None) -> XunleiClient:
    cfg = settings or get_settings()
    return XunleiClient(
        cfg.xunlei_url,
        download_path=cfg.xunlei_download_path,
        timeout_seconds=cfg.xunlei_timeout_seconds,
    )


def get_xunlei_client_optional() -> XunleiClient | None:
    settings = get_settings()
    if not (settings.xunlei_url or '').strip():
        return None
    return build_xunlei_client(settings)


def _require_client(client: XunleiClient | None) -> XunleiClient:
    if client is not None:
        return client
    settings = get_settings()
    if not (settings.xunlei_url or '').strip():
        raise HTTPException(status_code=503, detail='尚未配置 XUNLEI_URL')
    try:
        return build_xunlei_client(settings)
    except XunleiConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


def _require_runner(
    client: XunleiClient,
    *,
    include_root_folder: bool = True,
    create_download_path: bool = False,
) -> XunleiRunnerInfo:
    try:
        return client.require_runner(
            include_root_folder=include_root_folder,
            create_download_path=create_download_path,
        )
    except XunleiConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except XunleiAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc) or '迅雷尚未登录或未绑定设备') from exc
    except XunleiConnectionError as exc:
        raise HTTPException(status_code=503, detail=f'无法连接迅雷服务: {exc}') from exc
    except XunleiError as exc:
        raise HTTPException(status_code=503, detail=f'迅雷服务异常: {exc}') from exc


def _safe_int(value: Any, default: int = 0) -> int:
    if value is None or value == '':
        return default
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return default


def _safe_info_hash(raw_info_hash: str, magnet_uri: str = '') -> str:
    if raw_info_hash:
        try:
            normalized = normalize_info_hash(raw_info_hash)
            if normalized:
                return normalized.lower()
        except ValueError:
            pass
    if magnet_uri:
        try:
            extracted = extract_info_hash_from_magnet(magnet_uri)
            if extracted:
                return extracted.lower()
        except ValueError:
            pass
    return ''


def _parse_remote_task(raw: dict[str, Any]) -> dict[str, Any]:
    task_id = str(raw.get('id') or '').strip()
    params = raw.get('params') if isinstance(raw.get('params'), dict) else {}
    phase = map_xunlei_phase(raw.get('phase'))

    raw_progress = raw.get('progress')
    if raw_progress is None or raw_progress == '':
        progress = 100 if phase == 'complete' else 0
    else:
        progress = min(100, _safe_int(raw_progress, default=0))
        if phase == 'complete' and progress == 0:
            progress = 100

    speed_source = params.get('speed') if params.get('speed') is not None else raw.get('speed')
    speed_bytes = _safe_int(speed_source, default=0) if phase == 'running' else 0

    real_path = str(params.get('real_path') or '').strip()
    parent_folder_id = str(params.get('parent_folder_id') or '').strip()
    sub_file_index = str(params.get('sub_file_index') or '').strip()
    task_file_id = str(raw.get('file_id') or params.get('file_id') or '').strip()
    file_size = _safe_int(raw.get('file_size') or params.get('file_size'), default=0)
    name = str(raw.get('name') or raw.get('file_name') or '').strip()

    if phase == 'error':
        error_message = (
            str(raw.get('message') or params.get('error_msg') or params.get('message') or '').strip()
            or '下载任务出错'
        )
    else:
        error_message = ''

    info_hash = _safe_info_hash(
        str(params.get('info_hash') or ''),
        str(params.get('url') or ''),
    )

    return {
        'task_id': task_id,
        'task_file_id': task_file_id,
        'info_hash': info_hash,
        'phase': phase,
        'progress': progress,
        'speed_bytes': speed_bytes,
        'real_path': real_path,
        'parent_folder_id': parent_folder_id,
        'sub_file_index': sub_file_index,
        'file_size': file_size,
        'name': name,
        'error_message': error_message,
    }


def _populate_selected_target_names(
    archive_name: str,
    selected_files: list[dict[str, Any]],
    custom_file_names: dict[int, str] | None = None,
) -> list[dict[str, Any]]:
    if not selected_files:
        return []
    targets_by_idx = build_target_video_names(
        archive_name,
        selected_files,
        custom_file_names,
        allow_explicit_selected_ext=True,
    )
    updated: list[dict[str, Any]] = []
    for item in selected_files:
        copied = dict(item)
        f_idx = int(copied.get('file_index', 0))
        if f_idx in targets_by_idx:
            copied['target_name'] = targets_by_idx[f_idx]
        else:
            copied.setdefault('target_name', '')
        updated.append(copied)
    return updated


def _is_video_spec(spec: dict[str, Any]) -> bool:
    name = str(spec.get('name') or '')
    ext = Path(name).suffix.lower().lstrip('.')
    if ext in INCOMPLETE_EXTENSIONS:
        return False
    if is_video_resource(name, str(spec.get('mime_type') or '')):
        return True
    if ext and ext not in NON_VIDEO_AUX_EXTENSIONS:
        return True
    f_idx = spec.get('file_index')
    return not ext and name == f'file_{f_idx}'


def _execute_video_rename_for_download(
    active_client: XunleiClient,
    runner: XunleiRunnerInfo,
    dl: XunleiDownload,
    *,
    custom_file_names: dict[int, str] | None = None,
) -> bool:
    start_fid = (dl.task_file_id or '').strip()
    if not start_fid:
        parent_fid = (dl.parent_folder_id or '').strip()
        root_fid = (runner.root_folder_id or '').strip()
        same_as_default_path = (
            bool(runner.default_download_path)
            and bool(dl.target_path)
            and dl.target_path.rstrip('/') == runner.default_download_path.rstrip('/')
        )
        if parent_fid and root_fid and parent_fid != root_fid and not same_as_default_path:
            start_fid = parent_fid
        else:
            dl.rename_status = 'failed'
            dl.rename_error = '缺少任务独立文件句柄，跳过根目录遍历以防误改其他文件'
            return False

    extra_allowed_names: list[str] = []
    for item in dl.selected_files or []:
        if isinstance(item, dict):
            if item.get('name'):
                extra_allowed_names.append(str(item['name']))
            if item.get('target_name'):
                extra_allowed_names.append(str(item['target_name']))
    for prev in dl.renamed_files or []:
        if isinstance(prev, dict) and prev.get('new_name'):
            extra_allowed_names.append(str(prev['new_name']))

    try:
        leaves = active_client.list_video_leaves(
            runner.space,
            start_fid,
            max_depth=6,
            extra_allowed_names=extra_allowed_names,
        )
    except Exception as exc:
        dl.rename_status = 'failed'
        dl.rename_error = f'查询迅雷任务文件列表失败: {exc}'
        return False

    if not leaves:
        dl.rename_status = 'failed'
        dl.rename_error = '未在任务目录中找到已落盘的视频文件'
        return False

    raw_selected = [dict(item) for item in (dl.selected_files or []) if isinstance(item, dict)]
    if raw_selected:
        raw_selected = _populate_selected_target_names(
            dl.archive_name,
            raw_selected,
            custom_file_names,
        )
    video_specs = [spec for spec in raw_selected if _is_video_spec(spec)]

    plan: list[tuple[dict[str, Any], dict[str, Any] | None, str]] = []
    if video_specs:
        prev_old_by_new: dict[str, str] = {}
        for prev in dl.renamed_files or []:
            if isinstance(prev, dict) and prev.get('new_name') and prev.get('old_name'):
                prev_old_by_new[str(prev['new_name']).lower()] = str(prev['old_name']).lower()

        unmatched_leaves = list(leaves)
        unmatched_specs = list(video_specs)

        def _claim_pair(spec_obj: dict[str, Any], leaf_obj: dict[str, Any]) -> None:
            unmatched_specs.remove(spec_obj)
            unmatched_leaves.remove(leaf_obj)
            plan.append((leaf_obj, spec_obj, str(spec_obj.get('target_name') or dl.archive_name)))

        # Pass 0: already renamed to exact target_name (idempotency)
        for spec in list(unmatched_specs):
            target = str(spec.get('target_name') or '')
            if not target:
                continue
            hit = next((lf for lf in unmatched_leaves if lf['name'] == target), None)
            if hit is not None:
                _claim_pair(spec, hit)

        # Pass 1: match via tracked vfs_file_id or previous renamed_files chain
        for spec in list(unmatched_specs):
            tracked_fid = str(spec.get('vfs_file_id') or '').strip()
            spec_orig_lower = str(spec.get('name') or '').lower()
            hit = None
            if tracked_fid:
                hit = next((lf for lf in unmatched_leaves if lf['id'] == tracked_fid), None)
            if hit is None and spec_orig_lower:
                hit = next(
                    (
                        lf
                        for lf in unmatched_leaves
                        if prev_old_by_new.get(lf['name'].lower()) == spec_orig_lower
                    ),
                    None,
                )
            if hit is not None:
                _claim_pair(spec, hit)

        # Pass 2: original name + size
        for spec in list(unmatched_specs):
            spec_name_lower = str(spec.get('name') or '').lower()
            spec_size = _safe_int(spec.get('file_size'), 0)
            hit = next(
                (
                    lf
                    for lf in unmatched_leaves
                    if lf['name'].lower() == spec_name_lower
                    and (spec_size <= 0 or lf['size'] <= 0 or lf['size'] == spec_size)
                ),
                None,
            )
            if hit is not None:
                _claim_pair(spec, hit)

        # Pass 3: original name only
        for spec in list(unmatched_specs):
            spec_name_lower = str(spec.get('name') or '').lower()
            hit = next((lf for lf in unmatched_leaves if lf['name'].lower() == spec_name_lower), None)
            if hit is not None:
                _claim_pair(spec, hit)

        # Pass 4: exact byte size (> 0)
        for spec in list(unmatched_specs):
            spec_size = _safe_int(spec.get('file_size'), 0)
            if spec_size <= 0:
                continue
            hit = next((lf for lf in unmatched_leaves if lf['size'] == spec_size), None)
            if hit is not None:
                _claim_pair(spec, hit)

        # Pass 5: positional fallback for remaining selected video files
        for spec, lf in list(zip(list(unmatched_specs), list(unmatched_leaves))):
            _claim_pair(spec, lf)
    else:
        for lf, target_name in build_leaf_video_names(dl.archive_name, leaves, custom_file_names):
            plan.append((lf, None, target_name))

    if not plan:
        dl.rename_status = 'failed'
        dl.rename_error = '未能匹配到需要重命名的目标视频文件'
        return False

    used_by_parent: dict[str, set[str]] = {}
    renamed_records: list[dict[str, str]] = []

    try:
        for lf, spec, raw_target in plan:
            real_ext = str(lf.get('ext') or Path(lf['name']).suffix.lstrip('.')).lower()
            desired_stem = sanitize_archive_name(
                _strip_any_known_video_or_trailing_ext(raw_target, real_ext),
                fallback='video',
                max_length=110,
            )
            parent_key = str(lf.get('parent_id') or '')
            used_set = used_by_parent.setdefault(parent_key, set())
            final_name = _dedupe_filename(desired_stem, real_ext, used_set)

            old_name = lf['name']
            if old_name == final_name:
                final_real_path = lf.get('real_path') or ''
            else:
                updated_node = active_client.rename_file(runner.space, lf['id'], final_name)
                node_params = (
                    updated_node.get('params')
                    if isinstance(updated_node, dict) and isinstance(updated_node.get('params'), dict)
                    else {}
                )
                final_real_path = str(
                    node_params.get('RealPath') or node_params.get('real_path') or ''
                ).strip()
                if not final_real_path and lf.get('real_path'):
                    orig_path = str(lf['real_path'])
                    sep_idx = max(orig_path.rfind('/'), orig_path.rfind('\\'))
                    final_real_path = (
                        f'{orig_path[: sep_idx + 1]}{final_name}' if sep_idx >= 0 else final_name
                    )

            if spec is not None:
                spec['target_name'] = final_name
                spec['vfs_file_id'] = lf['id']

            renamed_records.append({
                'file_id': lf['id'],
                'old_name': old_name,
                'new_name': final_name,
                'real_path': final_real_path,
            })
    except Exception as exc:
        dl.rename_status = 'failed'
        dl.rename_error = f'重命名视频文件失败: {exc}'
        return False

    if raw_selected:
        dl.selected_files = [dict(item) for item in raw_selected]

    if (
        len(renamed_records) == 1
        and dl.target_path
        and renamed_records[0]['old_name'] != renamed_records[0]['new_name']
        and dl.target_path.endswith('/' + renamed_records[0]['old_name'])
    ):
        dl.target_path = (
            dl.target_path[: -len(renamed_records[0]['old_name'])] + renamed_records[0]['new_name']
        )

    dl.rename_status = 'renamed'
    dl.renamed_files = renamed_records
    dl.rename_error = ''
    return True


def _apply_tasks_sync(
    session: Session,
    runner: XunleiRunnerInfo,
    raw_tasks: list[dict[str, Any]],
    *,
    client: XunleiClient | None = None,
    only_content: ContentItem | None = None,
    task_limit: int = 100,
    auto_rename: bool = True,
) -> XunleiSyncResult:
    parsed_tasks = [_parse_remote_task(item) for item in raw_tasks]
    active_count = sum(1 for item in parsed_tasks if item['phase'] in ('pending', 'running', 'paused'))
    completed_count = sum(1 for item in parsed_tasks if item['phase'] == 'complete')
    error_count = sum(1 for item in parsed_tasks if item['phase'] == 'error')

    by_task_id: dict[str, dict[str, Any]] = {
        item['task_id']: item for item in parsed_tasks if item['task_id']
    }
    by_info_hash: dict[str, dict[str, Any]] = {}
    for item in parsed_tasks:
        ih = item['info_hash']
        if not ih or len(ih) != 40:
            continue
        current = by_info_hash.get(ih)
        if current is None or _PHASE_PRIORITY.get(item['phase'], 0) > _PHASE_PRIORITY.get(current['phase'], 0):
            by_info_hash[ih] = item

    now = utcnow()
    synced_records = 0
    matched_by_hash = 0
    renamed_count = 0

    dl_query = select(XunleiDownload)
    if only_content is not None:
        dl_query = dl_query.where(XunleiDownload.content_id == only_content.id)
    existing_downloads = list(session.scalars(dl_query).all())

    for dl in existing_downloads:
        matched = by_task_id.get(dl.xunlei_task_id) if dl.xunlei_task_id else None
        if matched is None and dl.info_hash:
            matched = by_info_hash.get(dl.info_hash.lower())

        if matched is not None:
            if matched['task_id']:
                dl.xunlei_task_id = matched['task_id']
            if matched['task_file_id']:
                dl.task_file_id = matched['task_file_id']
            if runner.space:
                dl.space = runner.space
            if matched['info_hash'] and not dl.info_hash:
                dl.info_hash = matched['info_hash']
            dl.phase = matched['phase']
            dl.progress = matched['progress']
            dl.speed_bytes = matched['speed_bytes']
            if matched['real_path']:
                dl.target_path = matched['real_path']
            if matched['parent_folder_id'] and not dl.parent_folder_id:
                dl.parent_folder_id = matched['parent_folder_id']
            if matched['sub_file_index'] and not dl.sub_file_index:
                dl.sub_file_index = matched['sub_file_index']
            if matched['file_size'] > 0 and (dl.total_bytes == 0 or matched['phase'] == 'complete'):
                dl.total_bytes = matched['file_size']
            dl.error_message = matched['error_message']
            dl.synced_at = now
            dl.updated_at = now
            synced_records += 1
        elif (
            only_content is None
            and dl.xunlei_task_id
            and dl.phase in ('pending', 'running', 'paused')
            and len(parsed_tasks) < task_limit
        ):
            dl.phase = 'missing'
            dl.speed_bytes = 0
            dl.synced_at = now
            dl.updated_at = now
            synced_records += 1

        if (
            auto_rename
            and client is not None
            and dl.phase == 'complete'
            and dl.rename_videos
            and dl.rename_status == 'waiting'
        ):
            try:
                if _execute_video_rename_for_download(client, runner, dl):
                    renamed_count += 1
                dl.updated_at = now
            except Exception as exc:
                dl.rename_status = 'failed'
                dl.rename_error = str(exc)
                dl.updated_at = now

    if by_info_hash:
        if only_content is not None:
            candidates = []
            if only_content.download is None and not existing_downloads:
                ih = _safe_info_hash(only_content.info_hash, only_content.magnet_uri)
                if ih in by_info_hash:
                    candidates = [(only_content, ih)]
        else:
            unmatched_contents = list(
                session.scalars(
                    select(ContentItem).where(
                        func.lower(ContentItem.info_hash).in_(list(by_info_hash.keys())),
                        ~exists(
                            select(XunleiDownload.id).where(XunleiDownload.content_id == ContentItem.id)
                        ),
                    )
                ).all()
            )
            candidates = [
                (content, content.info_hash.lower())
                for content in unmatched_contents
                if content.info_hash and content.info_hash.lower() in by_info_hash
            ]

        for content, ih in candidates:
            matched = by_info_hash[ih]
            archive_name = sanitize_archive_name(
                matched['name'] or content.title_clean or content.title_raw,
                fallback=content.content_key,
            )
            new_dl = XunleiDownload(
                content_id=content.id,
                info_hash=ih,
                xunlei_task_id=matched['task_id'],
                task_file_id=matched['task_file_id'],
                space=runner.space,
                archive_name=archive_name,
                parent_folder_id=matched['parent_folder_id'],
                target_path=matched['real_path'] or runner.default_download_path,
                sub_file_index=matched['sub_file_index'],
                selected_files=[],
                total_bytes=matched['file_size'],
                phase=matched['phase'],
                progress=matched['progress'],
                speed_bytes=matched['speed_bytes'],
                error_message=matched['error_message'],
                rename_videos=False,
                rename_status='disabled',
                renamed_files=[],
                rename_error='',
                created_at=now,
                updated_at=now,
                synced_at=now,
            )
            content.download = new_dl
            session.add(new_dl)
            matched_by_hash += 1
            synced_records += 1

    session.flush()
    return XunleiSyncResult(
        synced_records=synced_records,
        matched_by_hash=matched_by_hash,
        active_count=active_count,
        completed_count=completed_count,
        error_count=error_count,
        renamed_count=renamed_count,
    )


def get_xunlei_status(
    session: Session,
    *,
    client: XunleiClient | None = None,
) -> XunleiHealthRead:
    settings = get_settings()
    raw_url = (settings.xunlei_url or '').strip()
    if not raw_url and client is None:
        return XunleiHealthRead(
            configured=False,
            url='',
            reachable=False,
            logged_in=False,
            detail='尚未配置 XUNLEI_URL',
        )

    url = (client.root_url if client is not None else raw_url).rstrip('/')
    try:
        active_client = client if client is not None else build_xunlei_client(settings)
        runner = active_client.discover_runner(include_root_folder=True)
    except XunleiConfigurationError as exc:
        return XunleiHealthRead(
            configured=True,
            url=url,
            reachable=True,
            logged_in=True,
            detail=str(exc),
        )
    except XunleiConnectionError as exc:
        return XunleiHealthRead(
            configured=True,
            url=url,
            reachable=False,
            logged_in=False,
            detail=f'无法连接迅雷服务: {exc}',
        )
    except XunleiAuthError as exc:
        return XunleiHealthRead(
            configured=True,
            url=url,
            reachable=True,
            logged_in=False,
            detail=str(exc) or '迅雷尚未登录或未绑定设备',
        )
    except Exception as exc:
        return XunleiHealthRead(
            configured=True,
            url=url,
            reachable=False,
            logged_in=False,
            detail=f'无法连接迅雷服务: {exc}',
        )

    if not runner.logged_in or not runner.space:
        return XunleiHealthRead(
            configured=True,
            url=url,
            reachable=True,
            logged_in=False,
            runner_phase=runner.runner_phase,
            version=runner.version,
            detail='迅雷服务在线，但尚未登录绑定迅雷账号',
        )

    active_count = 0
    completed_count = 0
    error_count = 0
    detail = ''
    try:
        raw_tasks = active_client.list_download_tasks(runner.space, limit=100)
        sync_stats = _apply_tasks_sync(
            session,
            runner,
            raw_tasks,
            client=active_client,
            task_limit=100,
        )
        session.commit()
        active_count = sync_stats.active_count
        completed_count = sync_stats.completed_count
        error_count = sync_stats.error_count
    except Exception as exc:
        session.rollback()
        detail = f'状态已连通，但同步任务列表失败: {exc}'

    return XunleiHealthRead(
        configured=True,
        url=url,
        reachable=True,
        logged_in=True,
        runner_phase=runner.runner_phase,
        version=runner.version,
        default_download_path=runner.default_download_path,
        free_bytes=runner.free_bytes,
        limit_bytes=runner.limit_bytes,
        usage_bytes=runner.usage_bytes,
        active_tasks_count=active_count,
        completed_tasks_count=completed_count,
        error_tasks_count=error_count,
        detail=detail,
    )


def sync_xunlei_tasks(
    session: Session,
    *,
    client: XunleiClient | None = None,
    limit: int = 100,
) -> XunleiSyncResult:
    active_client = _require_client(client)
    runner = _require_runner(active_client, include_root_folder=True)
    try:
        raw_tasks = active_client.list_download_tasks(runner.space, limit=limit)
    except XunleiAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except XunleiError as exc:
        raise HTTPException(status_code=503, detail=f'拉取迅雷任务列表失败: {exc}') from exc

    result = _apply_tasks_sync(
        session,
        runner,
        raw_tasks,
        client=active_client,
        task_limit=limit,
    )
    session.commit()
    return result


def preview_content_magnet(
    session: Session,
    content: ContentItem,
    *,
    client: XunleiClient | None = None,
) -> XunleiPreviewRead:
    try:
        magnet_uri = validate_magnet_uri(content.magnet_uri)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f'该内容没有有效的磁力链接: {exc}') from exc

    settings = get_settings()
    active_client = _require_client(client)
    runner = _require_runner(active_client, include_root_folder=True)

    # Lightweight sync for this content so existing_download reflects live Xunlei state.
    try:
        raw_tasks = active_client.list_download_tasks(runner.space, limit=100)
        _apply_tasks_sync(
            session,
            runner,
            raw_tasks,
            client=active_client,
            only_content=content,
            task_limit=100,
        )
        session.commit()
        refreshed = session.scalar(content_query().where(ContentItem.id == content.id))
        if refreshed is not None:
            content = refreshed
    except Exception:
        session.rollback()

    suggested_archive_name = sanitize_archive_name(
        content.title_clean or content.title_raw,
        fallback=content.content_key,
    )
    existing_summary = (
        DownloadSummaryRead.model_validate(content.download)
        if content.download is not None
        else None
    )

    try:
        resources, fallback_reason = active_client.preview_magnet(magnet_uri)
    except XunleiAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if not resources:
        return XunleiPreviewRead(
            content_id=content.id,
            magnet_uri=magnet_uri,
            resolved=False,
            fallback_reason=fallback_reason or '暂未解析到磁力文件列表，可直接整包推送',
            root_name='',
            is_dir=False,
            suggested_archive_name=suggested_archive_name,
            default_create_subfolder=settings.xunlei_default_subfolder,
            default_download_path=runner.default_download_path,
            free_bytes=runner.free_bytes,
            files=[],
            stats=XunleiPreviewStats(),
            existing_download=existing_summary,
        )

    root_name, is_dir = inspect_xunlei_root(resources)
    flattened = flatten_xunlei_resources(resources, min_video_mb=settings.xunlei_min_video_mb)
    if not flattened:
        return XunleiPreviewRead(
            content_id=content.id,
            magnet_uri=magnet_uri,
            resolved=False,
            fallback_reason='磁力解析结果中未发现可下载文件，可尝试整包推送',
            root_name=root_name,
            is_dir=is_dir,
            suggested_archive_name=suggested_archive_name,
            default_create_subfolder=settings.xunlei_default_subfolder,
            default_download_path=runner.default_download_path,
            free_bytes=runner.free_bytes,
            files=[],
            stats=XunleiPreviewStats(),
            existing_download=existing_summary,
        )

    files = [XunleiResourceFileRead(**item) for item in flattened]
    stats = XunleiPreviewStats(
        total_files=len(files),
        main_video_count=sum(1 for f in files if f.category == 'main_video'),
        promo_video_count=sum(1 for f in files if f.category == 'promo_or_small_video'),
        junk_count=sum(1 for f in files if f.category == 'junk'),
        recommended_bytes=sum(f.file_size for f in files if f.recommended),
        total_bytes=sum(f.file_size for f in files),
    )

    return XunleiPreviewRead(
        content_id=content.id,
        magnet_uri=magnet_uri,
        resolved=True,
        fallback_reason='',
        root_name=root_name,
        is_dir=is_dir,
        suggested_archive_name=suggested_archive_name,
        default_create_subfolder=settings.xunlei_default_subfolder,
        default_download_path=runner.default_download_path,
        free_bytes=runner.free_bytes,
        files=files,
        stats=stats,
        existing_download=existing_summary,
    )


def _build_content_read(session: Session, content: ContentItem):
    return content_read(
        content,
        active_model_version(session),
        is_watched=content.id in watched_content_ids(session, [content.id]),
        labeled_at=labeled_at_map(session, [content]).get(content.id),
    )


def create_content_download(
    session: Session,
    content: ContentItem,
    payload: XunleiDownloadCreate,
    *,
    client: XunleiClient | None = None,
) -> XunleiDownloadResult:
    try:
        magnet_uri = validate_magnet_uri(content.magnet_uri)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f'该内容没有有效的磁力链接: {exc}') from exc

    if payload.selected_file_indexes is not None:
        if len(payload.selected_file_indexes) == 0:
            raise HTTPException(status_code=422, detail='请至少选择一个要下载的文件')
        if any(int(idx) < 0 for idx in payload.selected_file_indexes):
            raise HTTPException(status_code=422, detail='文件索引不能为负数')

    if (
        content.download is not None
        and content.download.phase in ('pending', 'running', 'paused', 'complete')
        and not payload.allow_duplicate
    ):
        return XunleiDownloadResult(
            created=False,
            deduplicated=True,
            download=DownloadSummaryRead.model_validate(content.download),
            content=_build_content_read(session, content),
        )

    settings = get_settings()
    active_client = _require_client(client)
    runner = _require_runner(
        active_client,
        include_root_folder=True,
        create_download_path=True,
    )
    if not runner.root_folder_id:
        raise HTTPException(status_code=503, detail='未找到迅雷默认下载目录')

    selected_files: list[dict[str, Any]] = []
    total_bytes = 0
    total_file_count = 1
    sub_file_index = ''
    is_dir_torrent = True

    if payload.selected_file_indexes is not None:
        requested_indexes = sorted({int(idx) for idx in payload.selected_file_indexes})
        sub_file_index = compress_sub_file_indices(requested_indexes)

        try:
            resources, _ = active_client.preview_magnet(magnet_uri)
        except XunleiAuthError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if resources:
            _, is_dir_torrent = inspect_xunlei_root(resources)
        flattened = (
            flatten_xunlei_resources(resources, min_video_mb=settings.xunlei_min_video_mb)
            if resources
            else []
        )
        if flattened:
            by_index = {int(item['file_index']): item for item in flattened}
            missing = [idx for idx in requested_indexes if idx not in by_index]
            if missing:
                raise HTTPException(status_code=422, detail=f'所选文件索引不存在: {missing}')
            selected_files = [
                {
                    'file_index': idx,
                    'name': by_index[idx]['name'],
                    'relative_path': by_index[idx]['relative_path'],
                    'file_size': int(by_index[idx]['file_size']),
                }
                for idx in requested_indexes
            ]
            total_bytes = sum(item['file_size'] for item in selected_files)
            root_count = _safe_int(
                (resources[0] if resources and isinstance(resources[0], dict) else {}).get('file_count'),
                default=len(flattened),
            )
            total_file_count = max(len(flattened), root_count)
        else:
            selected_files = [
                {
                    'file_index': idx,
                    'name': f'file_{idx}',
                    'relative_path': '',
                    'file_size': 0,
                }
                for idx in requested_indexes
            ]
            total_bytes = 0
            total_file_count = len(requested_indexes)

    raw_archive = sanitize_archive_name(
        payload.archive_name or content.title_clean or content.title_raw,
        fallback=content.content_key,
    )
    single_video_ext = ''
    if len(selected_files) == 1 and not is_dir_torrent:
        ext_cand = Path(selected_files[0]['name']).suffix.lower().lstrip('.')
        if ext_cand in VIDEO_EXTENSIONS:
            single_video_ext = ext_cand

    if payload.create_subfolder:
        folder_name = sanitize_archive_name(
            strip_video_extension(raw_archive),
            fallback=content.content_key,
        )
        archive_name = folder_name
        try:
            parent_folder_id, subfolder_path = active_client.ensure_subfolder(
                runner.space,
                runner.root_folder_id,
                folder_name,
                root_path=runner.default_download_path,
            )
        except XunleiAuthError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except XunleiError as exc:
            raise HTTPException(status_code=503, detail=f'创建迅雷归档子目录失败: {exc}') from exc

        target_path = subfolder_path or f"{runner.default_download_path.rstrip('/')}/{folder_name}"
        task_name = f'{folder_name}.{single_video_ext}' if single_video_ext else folder_name
    else:
        base_name = (
            sanitize_archive_name(strip_video_extension(raw_archive), fallback=content.content_key)
            if single_video_ext
            else raw_archive
        )
        archive_name = base_name
        parent_folder_id = runner.root_folder_id
        target_path = runner.default_download_path
        task_name = f'{base_name}.{single_video_ext}' if single_video_ext else base_name

    if selected_files:
        selected_files = _populate_selected_target_names(
            archive_name,
            selected_files,
            payload.custom_file_names,
        )

    try:
        created_task = active_client.create_url_task(
            space=runner.space,
            magnet_uri=magnet_uri,
            task_name=task_name,
            parent_folder_id=parent_folder_id,
            total_bytes=total_bytes,
            total_file_count=total_file_count,
            sub_file_index=sub_file_index,
        )
    except XunleiRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except XunleiAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except XunleiAPIError as exc:
        raise HTTPException(status_code=503, detail=f'创建迅雷下载任务失败: {exc}') from exc
    except XunleiError as exc:
        raise HTTPException(status_code=503, detail=f'无法连接迅雷服务: {exc}') from exc

    parsed_created = _parse_remote_task(created_task)
    info_hash = _safe_info_hash(content.info_hash, magnet_uri) or parsed_created['info_hash']
    now = utcnow()
    resolved_target_path = parsed_created['real_path'] or target_path
    rename_videos = bool(payload.rename_videos)
    initial_rename_status = 'waiting' if rename_videos else 'disabled'

    if content.download is not None:
        dl = content.download
        dl.info_hash = info_hash
        dl.xunlei_task_id = parsed_created['task_id']
        dl.task_file_id = parsed_created['task_file_id']
        dl.space = runner.space
        dl.archive_name = archive_name
        dl.parent_folder_id = parent_folder_id
        dl.target_path = resolved_target_path
        dl.sub_file_index = sub_file_index
        dl.selected_files = selected_files
        dl.total_bytes = total_bytes or parsed_created['file_size']
        dl.phase = parsed_created['phase']
        dl.progress = parsed_created['progress']
        dl.speed_bytes = parsed_created['speed_bytes']
        dl.error_message = parsed_created['error_message']
        dl.rename_videos = rename_videos
        dl.rename_status = initial_rename_status
        dl.renamed_files = []
        dl.rename_error = ''
        dl.updated_at = now
        dl.synced_at = now
    else:
        dl = XunleiDownload(
            content_id=content.id,
            info_hash=info_hash,
            xunlei_task_id=parsed_created['task_id'],
            task_file_id=parsed_created['task_file_id'],
            space=runner.space,
            archive_name=archive_name,
            parent_folder_id=parent_folder_id,
            target_path=resolved_target_path,
            sub_file_index=sub_file_index,
            selected_files=selected_files,
            total_bytes=total_bytes or parsed_created['file_size'],
            phase=parsed_created['phase'],
            progress=parsed_created['progress'],
            speed_bytes=parsed_created['speed_bytes'],
            error_message=parsed_created['error_message'],
            rename_videos=rename_videos,
            rename_status=initial_rename_status,
            renamed_files=[],
            rename_error='',
            created_at=now,
            updated_at=now,
            synced_at=now,
        )
        content.download = dl
        session.add(dl)

    if dl.phase == 'complete' and dl.rename_videos:
        try:
            _execute_video_rename_for_download(
                active_client,
                runner,
                dl,
                custom_file_names=payload.custom_file_names,
            )
        except Exception as exc:
            dl.rename_status = 'failed'
            dl.rename_error = str(exc)

    session.add(ViewEvent(content_id=content.id, event_type='push_xunlei'))
    session.flush()
    session.expire(content, ['download'])

    refreshed = session.scalar(content_query().where(ContentItem.id == content.id))
    assert refreshed is not None and refreshed.download is not None
    return XunleiDownloadResult(
        created=True,
        deduplicated=False,
        download=DownloadSummaryRead.model_validate(refreshed.download),
        content=_build_content_read(session, refreshed),
    )


def rename_content_download(
    session: Session,
    content: ContentItem,
    payload: XunleiRenameRequest,
    *,
    client: XunleiClient | None = None,
) -> XunleiRenameResult:
    active_client = _require_client(client)
    runner = _require_runner(active_client, include_root_folder=True)

    try:
        raw_tasks = active_client.list_download_tasks(runner.space, limit=100)
    except XunleiAuthError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except XunleiError as exc:
        raise HTTPException(status_code=503, detail=f'拉取迅雷任务列表失败: {exc}') from exc

    _apply_tasks_sync(
        session,
        runner,
        raw_tasks,
        client=active_client,
        only_content=content,
        task_limit=100,
        auto_rename=False,
    )
    session.flush()
    session.expire(content, ['download'])

    refreshed = session.scalar(content_query().where(ContentItem.id == content.id))
    if refreshed is None or refreshed.download is None:
        session.commit()
        raise HTTPException(status_code=404, detail='尚未找到关联的迅雷下载任务')

    dl = refreshed.download
    if (payload.archive_name or '').strip():
        dl.archive_name = sanitize_archive_name(
            strip_video_extension(payload.archive_name),
            fallback=refreshed.content_key,
        )
    elif not (dl.archive_name or '').strip():
        dl.archive_name = sanitize_archive_name(
            refreshed.title_clean or refreshed.title_raw,
            fallback=refreshed.content_key,
        )

    if dl.selected_files:
        dl.selected_files = _populate_selected_target_names(
            dl.archive_name,
            [dict(item) for item in dl.selected_files if isinstance(item, dict)],
            payload.custom_file_names,
        )

    dl.rename_videos = True
    now = utcnow()
    dl.updated_at = now

    if dl.phase != 'complete':
        dl.rename_status = 'waiting'
        dl.rename_error = ''
        session.commit()
        final_content = session.scalar(content_query().where(ContentItem.id == content.id))
        assert final_content is not None and final_content.download is not None
        return XunleiRenameResult(
            renamed=False,
            rename_status='waiting',
            renamed_files=[
                RenamedFileItem.model_validate(item)
                for item in (final_content.download.renamed_files or [])
            ],
            detail='任务尚未下载完成，将在完成后自动重命名视频文件',
            download=DownloadSummaryRead.model_validate(final_content.download),
            content=_build_content_read(session, final_content),
        )

    renamed_ok = _execute_video_rename_for_download(
        active_client,
        runner,
        dl,
        custom_file_names=payload.custom_file_names,
    )
    dl.updated_at = utcnow()
    session.commit()

    final_content = session.scalar(content_query().where(ContentItem.id == content.id))
    assert final_content is not None and final_content.download is not None
    final_dl = final_content.download
    return XunleiRenameResult(
        renamed=renamed_ok,
        rename_status=final_dl.rename_status,  # type: ignore[arg-type]
        renamed_files=[
            RenamedFileItem.model_validate(item) for item in (final_dl.renamed_files or [])
        ],
        detail='' if renamed_ok else final_dl.rename_error,
        download=DownloadSummaryRead.model_validate(final_dl),
        content=_build_content_read(session, final_content),
    )
