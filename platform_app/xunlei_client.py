from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlsplit

import httpx

from .domain.xunlei_selector import (
    INCOMPLETE_EXTENSIONS,
    NON_VIDEO_AUX_EXTENSIONS,
    is_video_resource,
)

XunleiPhaseLiteral = Literal['pending', 'running', 'paused', 'complete', 'error']

_UIAUTH_RE = re.compile(r'uiauth\(value\)\{\s*return\s*"([^"]+)"')

_PHASE_MAP: dict[str, XunleiPhaseLiteral] = {
    'PHASE_TYPE_PENDING': 'pending',
    'PHASE_TYPE_RUNNING': 'running',
    'PHASE_TYPE_PAUSED': 'paused',
    'PHASE_TYPE_COMPLETE': 'complete',
    'PHASE_TYPE_ERROR': 'error',
}

TOKEN_CACHE_TTL_SECONDS = 180.0


class XunleiError(Exception):
    """Base error for Xunlei remote client."""


class XunleiConfigurationError(XunleiError):
    """Raised when XUNLEI_URL is missing or invalid."""


class XunleiConnectionError(XunleiError):
    """Raised when Xunlei HTTP service cannot be reached or returns gateway/server failure."""


class XunleiAuthError(XunleiError):
    """Raised when Xunlei tokens cannot be acquired or account/runner is not bound."""


class XunleiRateLimitError(XunleiError):
    """Raised when Xunlei rejects task creation due to daily creation limit."""


class XunleiAPIError(XunleiError):
    """Raised when Xunlei returns an unexpected API-level error."""

    def __init__(self, message: str, *, status_code: int = 0, error_code: str = '') -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


@dataclass(slots=True)
class _CachedTokens:
    pan_auth: str
    syno_token: str
    expires_at: float


@dataclass(slots=True)
class XunleiRunnerInfo:
    logged_in: bool
    runner_phase: str = ''
    space: str = ''
    version: str = ''
    default_download_path: str = ''
    root_folder_id: str = ''
    limit_bytes: int | None = None
    usage_bytes: int | None = None
    free_bytes: int | None = None


_token_cache_lock = threading.Lock()
_token_cache: dict[tuple[str, int], _CachedTokens] = {}


def clear_xunlei_token_cache() -> None:
    with _token_cache_lock:
        _token_cache.clear()


def map_xunlei_phase(raw_phase: str | None) -> XunleiPhaseLiteral:
    if not raw_phase:
        return 'pending'
    return _PHASE_MAP.get(str(raw_phase).strip(), 'pending')


def _safe_optional_int(value: Any) -> int | None:
    if value is None or value == '':
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class XunleiClient:
    """HTTP client for cnk3x/xunlei Synology-emulated pan-xunlei-com CGI."""

    def __init__(
        self,
        xunlei_url: str,
        *,
        download_path: str = '',
        timeout_seconds: float = 12.0,
        token_ttl_seconds: float = TOKEN_CACHE_TTL_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        cleaned = (xunlei_url or '').strip().rstrip('/')
        if not cleaned:
            raise XunleiConfigurationError('尚未配置 XUNLEI_URL')
        self.root_url = cleaned
        self.download_path = (download_path or '').strip()
        self.cgi_base = f'{self.root_url}/webman/3rdparty/pan-xunlei-com/index.cgi/'
        self.timeout_seconds = float(timeout_seconds)
        self.token_ttl_seconds = float(token_ttl_seconds)
        self._transport = transport
        self._cache_key = (self.root_url, id(transport) if transport is not None else 0)

    def _make_http_client(self) -> httpx.Client:
        return httpx.Client(
            timeout=self.timeout_seconds,
            follow_redirects=True,
            trust_env=False,
            transport=self._transport,
        )

    def invalidate_tokens(self) -> None:
        with _token_cache_lock:
            _token_cache.pop(self._cache_key, None)

    def _get_tokens(self, client: httpx.Client, *, force_refresh: bool = False) -> tuple[str, str]:
        now = time.monotonic()
        if not force_refresh:
            with _token_cache_lock:
                cached = _token_cache.get(self._cache_key)
                if cached is not None and cached.expires_at > now:
                    return cached.pan_auth, cached.syno_token

        try:
            index_resp = client.get(self.cgi_base)
        except httpx.HTTPError as exc:
            raise XunleiConnectionError(f'{exc}') from exc

        if index_resp.status_code >= 500:
            raise XunleiConnectionError(f'迅雷入口响应异常 (HTTP {index_resp.status_code})')
        if index_resp.status_code in (401, 403):
            raise XunleiAuthError(f'迅雷入口需要鉴权 (HTTP {index_resp.status_code})')
        if index_resp.status_code >= 400:
            raise XunleiConnectionError(f'迅雷入口不可用 (HTTP {index_resp.status_code})')

        match = _UIAUTH_RE.search(index_resp.text)
        if not match or not match.group(1).strip():
            raise XunleiAuthError('无法从迅雷页面提取 pan_auth 令牌')
        pan_auth = match.group(1).strip()

        login_url = f'{self.root_url}/webman/login.cgi?enable_syno_token=yes'
        try:
            syno_resp = client.get(login_url)
        except httpx.HTTPError as exc:
            raise XunleiConnectionError(f'{exc}') from exc

        if syno_resp.status_code >= 500:
            raise XunleiConnectionError(f'获取 SynoToken 异常 (HTTP {syno_resp.status_code})')
        if syno_resp.status_code in (401, 403):
            raise XunleiAuthError(f'获取 SynoToken 被拒绝 (HTTP {syno_resp.status_code})')
        if syno_resp.status_code >= 400:
            raise XunleiConnectionError(f'获取 SynoToken 失败 (HTTP {syno_resp.status_code})')

        try:
            syno_payload = syno_resp.json()
        except ValueError as exc:
            raise XunleiAuthError('解析 SynoToken JSON 失败') from exc

        syno_token = str((syno_payload or {}).get('SynoToken') or '').strip()
        with _token_cache_lock:
            _token_cache[self._cache_key] = _CachedTokens(
                pan_auth=pan_auth,
                syno_token=syno_token,
                expires_at=time.monotonic() + self.token_ttl_seconds,
            )
        return pan_auth, syno_token

    def _build_url_and_headers(
        self,
        path: str,
        method: str,
        params: dict[str, Any] | None,
        pan_auth: str,
        syno_token: str,
    ) -> tuple[str, str, dict[str, str]]:
        parsed = urlsplit(path.lstrip('/'))
        rel_path = parsed.path.lstrip('/')
        actual_method = method.upper()
        if actual_method in ('PATCH', 'DELETE'):
            rel_path = f'method/{actual_method.lower()}/{rel_path}'
            actual_method = 'POST'

        query_pairs: list[tuple[str, str]] = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=True)
            if k not in ('pan_auth', 'device_space')
        ]
        if params:
            for key, value in params.items():
                if value is None or key in ('pan_auth', 'device_space'):
                    continue
                if isinstance(value, (list, tuple)):
                    for item in value:
                        if item is not None:
                            query_pairs.append((key, str(item)))
                else:
                    query_pairs.append((key, str(value)))

        query_pairs.append(('pan_auth', pan_auth))
        query_pairs.append(('device_space', ''))

        query_str = urlencode(query_pairs, doseq=True)
        full_url = f'{self.cgi_base}{rel_path}?{query_str}'
        headers = {
            'pan-auth': pan_auth,
            'x-syno-token': syno_token,
            'Device-Space': '',
            'Content-Type': 'application/json',
        }
        return actual_method, full_url, headers

    def _request(
        self,
        path: str,
        method: str = 'GET',
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        *,
        client: httpx.Client | None = None,
    ) -> dict[str, Any]:
        owns_client = client is None
        http = client if client is not None else self._make_http_client()
        try:
            for attempt in range(2):
                pan_auth, syno_token = self._get_tokens(http, force_refresh=attempt > 0)
                actual_method, full_url, headers = self._build_url_and_headers(
                    path,
                    method,
                    params,
                    pan_auth,
                    syno_token,
                )
                request_kwargs: dict[str, Any] = {'headers': headers}
                if json_body is not None:
                    request_kwargs['json'] = json_body

                try:
                    resp = http.request(actual_method, full_url, **request_kwargs)
                except httpx.HTTPError as exc:
                    raise XunleiConnectionError(f'{exc}') from exc

                if resp.status_code in (401, 403):
                    self.invalidate_tokens()
                    if attempt == 0:
                        continue
                    raise XunleiAuthError(f'迅雷鉴权失败 (HTTP {resp.status_code})')

                payload: dict[str, Any] = {}
                if resp.content:
                    try:
                        parsed_json = resp.json()
                        if isinstance(parsed_json, dict):
                            payload = parsed_json
                    except ValueError:
                        payload = {}

                error_code = str(payload.get('error') or '').strip()
                if error_code == 'task_daily_create_limit':
                    raise XunleiRateLimitError('迅雷今日创建下载任务数量已达上限')

                if resp.status_code >= 500:
                    detail = str(payload.get('error_description') or payload.get('message') or error_code or f'HTTP {resp.status_code}')
                    raise XunleiConnectionError(f'迅雷服务内部错误: {detail}')

                if resp.status_code >= 400:
                    detail = str(payload.get('error_description') or payload.get('message') or error_code or f'HTTP {resp.status_code}')
                    raise XunleiAPIError(detail, status_code=resp.status_code, error_code=error_code)

                if error_code:
                    detail = str(payload.get('error_description') or payload.get('message') or error_code)
                    raise XunleiAPIError(detail, status_code=resp.status_code, error_code=error_code)

                return payload
            raise XunleiAuthError('迅雷鉴权失败')
        finally:
            if owns_client:
                http.close()

    def _list_subfolders(
        self,
        space: str,
        parent_id: str,
        *,
        client: httpx.Client,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        folders: list[dict[str, Any]] = []
        seen_tokens: set[str] = set()
        page_token = ''
        for _ in range(max_pages):
            params: dict[str, Any] = {
                'space': space,
                'parent_id': parent_id,
                'limit': 200,
                'filters': json.dumps({'kind': {'eq': 'drive#folder'}}),
            }
            if page_token:
                params['page_token'] = page_token
            resp = self._request('drive/v1/files', params=params, client=client)
            raw_files = resp.get('files')
            if isinstance(raw_files, list):
                folders.extend(f for f in raw_files if isinstance(f, dict))
            next_token = str(resp.get('next_page_token') or '').strip()
            if not next_token or next_token in seen_tokens:
                break
            seen_tokens.add(next_token)
            page_token = next_token
        return folders

    def _resolve_configured_download_path(
        self,
        space: str,
        folders: list[dict[str, Any]],
        matched_folder: dict[str, Any] | None,
        default_path: str,
        *,
        create_missing: bool,
        client: httpx.Client,
    ) -> tuple[str, str]:
        raw_target = self.download_path.strip().replace('\\', '/')
        if not raw_target:
            root_id = str(matched_folder.get('id') or '') if matched_folder is not None else ''
            resolved_path = default_path
            if not resolved_path and matched_folder is not None:
                resolved_path = str((matched_folder.get('params') or {}).get('RealPath') or '')
            return root_id, resolved_path

        if raw_target.startswith('/'):
            target_norm = '/' + raw_target.strip('/') if raw_target.strip('/') else '/'
            best_folder: dict[str, Any] | None = None
            best_norm = ''
            for folder in folders:
                folder_real = str((folder.get('params') or {}).get('RealPath') or '').strip().replace('\\', '/')
                if not folder_real:
                    continue
                folder_norm = '/' + folder_real.strip('/') if folder_real.strip('/') else '/'
                is_match = (
                    target_norm == folder_norm
                    or (folder_norm == '/' and target_norm.startswith('/'))
                    or target_norm.startswith(folder_norm + '/')
                )
                if is_match and len(folder_norm) > len(best_norm):
                    best_folder = folder
                    best_norm = folder_norm

            if best_folder is None:
                raise XunleiConfigurationError(
                    f'配置的 XUNLEI_DOWNLOAD_PATH ({raw_target}) 不在迅雷已挂载下载目录下'
                )

            rel_tail = '' if target_norm == best_norm else target_norm[len(best_norm) :].lstrip('/')
            rel_parts = [part for part in rel_tail.split('/') if part and part != '.']
            cur_id = str(best_folder.get('id') or '')
            cur_path = best_norm
        else:
            if matched_folder is None:
                raise XunleiConfigurationError('未找到迅雷默认挂载根目录，无法解析 XUNLEI_DOWNLOAD_PATH')
            rel_parts = [part for part in raw_target.split('/') if part and part != '.']
            cur_id = str(matched_folder.get('id') or '')
            cur_path = (
                str((matched_folder.get('params') or {}).get('RealPath') or default_path)
                .strip()
                .replace('\\', '/')
                .rstrip('/')
            )

        if any(part == '..' for part in rel_parts):
            raise XunleiConfigurationError('配置的 XUNLEI_DOWNLOAD_PATH 不能包含 .. 路径段')

        for segment in rel_parts:
            if not cur_id:
                cur_path = f"{cur_path.rstrip('/')}/{segment}"
                continue
            children = self._list_subfolders(space, cur_id, client=client)
            existing = next((f for f in children if f.get('name') == segment), None)
            if existing is not None:
                cur_id = str(existing.get('id') or '')
                existing_real = str((existing.get('params') or {}).get('RealPath') or '').strip()
                cur_path = existing_real.rstrip('/') if existing_real else f"{cur_path.rstrip('/')}/{segment}"
            elif create_missing:
                created_resp = self._request(
                    'drive/v1/files',
                    method='POST',
                    json_body={
                        'parent_id': cur_id,
                        'name': segment,
                        'space': space,
                        'kind': 'drive#folder',
                    },
                    client=client,
                )
                file_obj = (
                    created_resp.get('file')
                    if isinstance(created_resp.get('file'), dict)
                    else created_resp
                )
                cur_id = str((file_obj or {}).get('id') or '')
                created_real = str(((file_obj or {}).get('params') or {}).get('RealPath') or '').strip()
                cur_path = created_real.rstrip('/') if created_real else f"{cur_path.rstrip('/')}/{segment}"
                if not cur_id:
                    raise XunleiAPIError(f'创建默认下载目录失败（缺少目录 ID）: {cur_path}')
            else:
                cur_id = ''
                cur_path = f"{cur_path.rstrip('/')}/{segment}"

        normalized_out = cur_path if cur_path.endswith('/') else f'{cur_path}/'
        return cur_id, normalized_out

    def discover_runner(
        self,
        *,
        include_root_folder: bool = True,
        create_download_path: bool = False,
    ) -> XunleiRunnerInfo:
        with self._make_http_client() as http:
            tasks_resp = self._request('drive/v1/tasks', params={'type': 'user#runner'}, client=http)
            tasks = tasks_resp.get('tasks')
            if not isinstance(tasks, list) or not tasks:
                return XunleiRunnerInfo(logged_in=False)

            runner = tasks[0] if isinstance(tasks[0], dict) else {}
            runner_params = runner.get('params') if isinstance(runner.get('params'), dict) else {}
            runner_phase = str(runner.get('phase') or '')
            space = str(runner_params.get('target') or runner.get('space') or '').strip()
            version = str(runner_params.get('version') or '')
            if not space:
                return XunleiRunnerInfo(
                    logged_in=False,
                    runner_phase=runner_phase,
                    version=version,
                )

            default_path = ''
            limit_bytes: int | None = None
            usage_bytes: int | None = None
            free_bytes: int | None = None

            downloads_raw = runner_params.get('downloads')
            downloads_list: list[Any] = []
            if isinstance(downloads_raw, str) and downloads_raw.strip():
                try:
                    parsed = json.loads(downloads_raw)
                    if isinstance(parsed, list):
                        downloads_list = parsed
                except ValueError:
                    downloads_list = []
            elif isinstance(downloads_raw, list):
                downloads_list = downloads_raw

            dict_mounts = [item for item in downloads_list if isinstance(item, dict)]
            if dict_mounts:
                chosen = next(
                    (item for item in dict_mounts if not bool(item.get('is_root_path'))),
                    dict_mounts[0],
                )
                default_path = str(chosen.get('path') or '')
                limit_bytes = _safe_optional_int(chosen.get('limit'))
                usage_bytes = _safe_optional_int(chosen.get('usage'))
                if limit_bytes is not None and usage_bytes is not None:
                    free_bytes = max(0, limit_bytes - usage_bytes)

            root_folder_id = ''
            if include_root_folder:
                files_resp = self._request(
                    'drive/v1/files',
                    params={
                        'space': space,
                        'limit': 200,
                        'parent_id': '',
                        'filters': json.dumps({'kind': {'eq': 'drive#folder'}}),
                        'with': ['withCategoryDiskMountPath', 'withCategoryDownloadPath'],
                    },
                    client=http,
                )
                raw_files = files_resp.get('files')
                folders = [item for item in raw_files if isinstance(item, dict)] if isinstance(raw_files, list) else []
                matched_folder: dict[str, Any] | None = None
                normalized_default = default_path.rstrip('/')
                if normalized_default:
                    matched_folder = next(
                        (
                            f
                            for f in folders
                            if str((f.get('params') or {}).get('RealPath') or '').rstrip('/') == normalized_default
                        ),
                        None,
                    )
                if matched_folder is None:
                    matched_folder = next(
                        (
                            f
                            for f in folders
                            if str((f.get('params') or {}).get('default') or '').lower() == 'true'
                        ),
                        None,
                    )
                if matched_folder is None and folders:
                    matched_folder = folders[0]

                root_folder_id, default_path = self._resolve_configured_download_path(
                    space,
                    folders,
                    matched_folder,
                    default_path,
                    create_missing=create_download_path,
                    client=http,
                )

            return XunleiRunnerInfo(
                logged_in=True,
                runner_phase=runner_phase,
                space=space,
                version=version,
                default_download_path=default_path,
                root_folder_id=root_folder_id,
                limit_bytes=limit_bytes,
                usage_bytes=usage_bytes,
                free_bytes=free_bytes,
            )

    def require_runner(
        self,
        *,
        include_root_folder: bool = True,
        create_download_path: bool = False,
    ) -> XunleiRunnerInfo:
        info = self.discover_runner(
            include_root_folder=include_root_folder,
            create_download_path=create_download_path,
        )
        if not info.logged_in or not info.space:
            raise XunleiAuthError('迅雷尚未登录或未绑定设备')
        return info

    def preview_magnet(self, magnet_uri: str) -> tuple[list[dict[str, Any]], str]:
        try:
            res = self._request(
                'drive/v1/resource/list',
                method='POST',
                json_body={'page_size': 2000, 'urls': magnet_uri},
            )
        except XunleiAuthError:
            raise
        except XunleiError as exc:
            return [], f'磁力元数据解析未完成（{exc}），可直接整包推送'

        list_obj = res.get('list') if isinstance(res.get('list'), dict) else {}
        resources = list_obj.get('resources') if isinstance(list_obj.get('resources'), list) else []
        valid_resources = [item for item in resources if isinstance(item, dict)]
        if not valid_resources:
            return [], '暂未解析到磁力文件列表（可能是冷门磁力），可直接整包推送'
        return valid_resources, ''

    def ensure_subfolder(
        self,
        space: str,
        root_folder_id: str,
        folder_name: str,
        *,
        root_path: str = '',
    ) -> tuple[str, str]:
        with self._make_http_client() as http:
            folder_list = self._list_subfolders(space, root_folder_id, client=http)
            existing = next((f for f in folder_list if f.get('name') == folder_name), None)

            if existing is not None:
                subfolder_id = str(existing.get('id') or '')
                real_path = str((existing.get('params') or {}).get('RealPath') or '')
            else:
                created_resp = self._request(
                    'drive/v1/files',
                    method='POST',
                    json_body={
                        'parent_id': root_folder_id,
                        'name': folder_name,
                        'space': space,
                        'kind': 'drive#folder',
                    },
                    client=http,
                )
                file_obj = created_resp.get('file') if isinstance(created_resp.get('file'), dict) else created_resp
                subfolder_id = str((file_obj or {}).get('id') or '')
                real_path = str(((file_obj or {}).get('params') or {}).get('RealPath') or '')

            if not subfolder_id:
                raise XunleiAPIError('创建或获取归档子目录失败：缺少目录 ID')

            if not real_path and root_path:
                real_path = f"{root_path.rstrip('/')}/{folder_name}"

            try:
                self._request(
                    'device/download_path',
                    method='POST',
                    json_body={'file_id': subfolder_id},
                    client=http,
                )
            except Exception:
                pass

            return subfolder_id, real_path

    def create_url_task(
        self,
        *,
        space: str,
        magnet_uri: str,
        task_name: str,
        parent_folder_id: str,
        total_bytes: int = 0,
        total_file_count: int = 1,
        sub_file_index: str = '',
        mime_type: str = '',
    ) -> dict[str, Any]:
        params_payload: dict[str, Any] = {
            'target': space,
            'url': magnet_uri,
            'total_file_count': str(max(1, int(total_file_count))),
            'parent_folder_id': parent_folder_id,
            'mime_type': mime_type or '',
            'file_id': '',
        }
        if sub_file_index:
            params_payload['sub_file_index'] = sub_file_index

        payload: dict[str, Any] = {
            'type': 'user#download-url',
            'name': task_name,
            'file_name': task_name,
            'file_size': str(max(0, int(total_bytes))),
            'space': space,
            'params': params_payload,
        }
        resp = self._request('drive/v1/task', method='POST', json_body=payload)
        task = resp.get('task')
        if isinstance(task, dict):
            return task
        return resp

    def list_download_tasks(self, space: str, limit: int = 100) -> list[dict[str, Any]]:
        resp = self._request(
            'drive/v1/tasks',
            params={
                'space': space,
                'limit': max(1, int(limit)),
                'filters': json.dumps({
                    'phase': {
                        'in': 'PHASE_TYPE_PENDING,PHASE_TYPE_RUNNING,PHASE_TYPE_PAUSED,PHASE_TYPE_ERROR,PHASE_TYPE_COMPLETE',
                    },
                    'type': {'in': 'user#download-url,user#download'},
                }),
            },
        )
        raw_tasks = resp.get('tasks')
        if not isinstance(raw_tasks, list):
            return []
        return [item for item in raw_tasks if isinstance(item, dict)]

    @staticmethod
    def _normalize_vfs_leaf(
        node: dict[str, Any],
        allowed_names_lower: set[str] | None = None,
    ) -> dict[str, Any] | None:
        name = str(node.get('name') or '').strip()
        if not name or name.lower().startswith('_____padding_file_'):
            return None
        ext = Path(name).suffix.lower().lstrip('.')
        if not ext or ext in INCOMPLETE_EXTENSIONS:
            return None
        params = node.get('params') if isinstance(node.get('params'), dict) else {}
        mime_type = str(
            node.get('mime_type') or params.get('mime_type') or ''
        ).strip().lower()
        explicitly_allowed = (
            allowed_names_lower is not None
            and name.lower() in allowed_names_lower
            and ext not in NON_VIDEO_AUX_EXTENSIONS
        )
        if not is_video_resource(name, mime_type) and not explicitly_allowed:
            return None
        file_id = str(node.get('id') or '').strip()
        if not file_id:
            return None
        raw_size = node.get('size') if node.get('size') is not None else node.get('file_size')
        size = _safe_optional_int(raw_size)
        return {
            'id': file_id,
            'name': name,
            'ext': ext,
            'mime_type': mime_type,
            'size': max(0, size) if size is not None else 0,
            'parent_id': str(node.get('parent_id') or '').strip(),
            'real_path': str(params.get('RealPath') or params.get('real_path') or '').strip(),
        }

    def list_video_leaves(
        self,
        space: str,
        start_file_id: str,
        *,
        max_depth: int = 6,
        extra_allowed_names: Iterable[str] | None = None,
    ) -> list[dict[str, Any]]:
        root_fid = (start_file_id or '').strip()
        if not root_fid:
            return []
        allowed_lower = {
            str(item).strip().lower()
            for item in (extra_allowed_names or ())
            if str(item).strip()
        }

        with self._make_http_client() as http:
            root_resp = self._request(
                f'drive/v1/files/{root_fid}',
                params={'space': space},
                client=http,
            )
            root_node = root_resp.get('file') if isinstance(root_resp.get('file'), dict) else root_resp
            if not isinstance(root_node, dict):
                return []

            kind = str(root_node.get('kind') or '').strip()
            if kind == 'drive#file' and not bool(root_node.get('is_dir')):
                leaf = self._normalize_vfs_leaf(root_node, allowed_lower)
                return [leaf] if leaf is not None else []

            leaves: list[dict[str, Any]] = []
            seen_leaf_ids: set[str] = set()
            visited_dirs: set[str] = {root_fid}
            queue: deque[tuple[str, int]] = deque([(root_fid, 0)])

            while queue:
                cur_id, depth = queue.popleft()
                if depth >= max_depth:
                    continue
                children_resp = self._request(
                    'drive/v1/files',
                    params={'space': space, 'parent_id': cur_id, 'limit': 200},
                    client=http,
                )
                raw_children = children_resp.get('files')
                children = (
                    [item for item in raw_children if isinstance(item, dict)]
                    if isinstance(raw_children, list)
                    else []
                )
                for child in children:
                    child_id = str(child.get('id') or '').strip()
                    child_kind = str(child.get('kind') or '').strip()
                    if child_kind == 'drive#folder' or bool(child.get('is_dir')):
                        if child_id and child_id not in visited_dirs:
                            visited_dirs.add(child_id)
                            queue.append((child_id, depth + 1))
                        continue
                    leaf = self._normalize_vfs_leaf(child, allowed_lower)
                    if leaf is not None and leaf['id'] not in seen_leaf_ids:
                        seen_leaf_ids.add(leaf['id'])
                        leaves.append(leaf)

            return leaves

    def rename_file(self, space: str, file_id: str, new_name: str) -> dict[str, Any]:
        resp = self._request(
            f'drive/v1/files/{file_id}',
            method='PATCH',
            params={'space': space},
            json_body={'id': file_id, 'name': new_name},
        )
        file_obj = resp.get('file')
        if isinstance(file_obj, dict):
            return file_obj
        return resp
