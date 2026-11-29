from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest
from sqlalchemy import select

from platform_app.auth import COOKIE_NAME
from platform_app.config import clear_settings_cache
from platform_app.database import configure_engine
from platform_app.main import app
from platform_app.models import ContentItem, ViewEvent
from platform_app.worker import PredictionWorker
from platform_app.xunlei_client import XunleiClient, clear_xunlei_token_cache
from platform_app.xunlei_service import get_xunlei_client_optional

MB = 1024 * 1024
HASH_1 = '1111111111111111111111111111111111111111'
HASH_2 = '2222222222222222222222222222222222222222'
HASH_3 = '3333333333333333333333333333333333333333'
HASH_4 = '4444444444444444444444444444444444444444'
HASH_5 = '5555555555555555555555555555555555555555'
HASH_6 = '6666666666666666666666666666666666666666'


class FakeXunleiServer:
    """In-memory fake cnk3x/xunlei CGI server backing httpx.MockTransport."""

    def __init__(self) -> None:
        self.pan_auth = 'jwt-token-initial'
        self.syno_token = 'syno-token-initial'
        self.logged_in = True
        self.reachable = True
        self.expire_first_api_call = False
        self.daily_limit_reached = False
        self.space = 'device_id#5326af94demo'
        self.default_path = '/home/lcg/thunder/downloads/'
        self.limit_bytes = 500 * 1024 * MB
        self.usage_bytes = 100 * 1024 * MB
        root_folder = {
            'id': 'folder_root_default',
            'kind': 'drive#folder',
            'name': 'downloads',
            'parent_id': '',
            'params': {'RealPath': '/home/lcg/thunder/downloads/', 'default': 'true'},
        }
        self.folders: list[dict[str, Any]] = [root_folder]
        self.vfs_nodes: dict[str, dict[str, Any]] = {'folder_root_default': root_folder}
        self.subfolders_by_parent: dict[str, list[dict[str, Any]]] = {'folder_root_default': []}
        self.resources_by_magnet: dict[str, list[dict[str, Any]]] = {}
        self.preview_error_magnets: set[str] = set()
        self.tasks: list[dict[str, Any]] = []
        self.recorded_requests: list[tuple[str, str, dict[str, list[str]], dict[str, str], Any]] = []
        self.token_fetches = 0
        self.download_path_calls: list[str] = []
        self.rename_calls: list[tuple[str, str, str]] = []

    def add_vfs_folder(self, folder_id: str, parent_id: str, name: str, real_path: str) -> dict[str, Any]:
        node = {
            'id': folder_id,
            'kind': 'drive#folder',
            'name': name,
            'parent_id': parent_id,
            'params': {'RealPath': real_path},
        }
        self.vfs_nodes[folder_id] = node
        self.subfolders_by_parent.setdefault(parent_id, []).append(node)
        self.subfolders_by_parent.setdefault(folder_id, [])
        return node

    def add_vfs_file(
        self,
        file_id: str,
        parent_id: str,
        name: str,
        size: int,
        real_path: str,
        *,
        mime_type: str = '',
    ) -> dict[str, Any]:
        node = {
            'id': file_id,
            'kind': 'drive#file',
            'name': name,
            'size': str(size),
            'parent_id': parent_id,
            'mime_type': mime_type,
            'params': {'RealPath': real_path},
        }
        self.vfs_nodes[file_id] = node
        if parent_id:
            self.subfolders_by_parent.setdefault(parent_id, []).append(node)
        return node

    def handler(self, request: httpx.Request) -> httpx.Response:
        if not self.reachable:
            raise httpx.ConnectError('connection refused', request=request)

        parsed = urlsplit(str(request.url))
        query = parse_qs(parsed.query, keep_blank_values=True)
        headers = {k.lower(): v for k, v in request.headers.items()}
        body = json.loads(request.content.decode('utf-8')) if request.content else None
        self.recorded_requests.append((request.method, parsed.path, query, headers, body))

        cgi_prefix = '/webman/3rdparty/pan-xunlei-com/index.cgi/'
        if parsed.path == cgi_prefix:
            self.token_fetches += 1
            html = f'<html><script>function uiauth(value){{ return "{self.pan_auth}" }}</script></html>'
            return httpx.Response(200, text=html)

        if parsed.path == '/webman/login.cgi':
            return httpx.Response(200, json={'SynoToken': self.syno_token})

        if not parsed.path.startswith(cgi_prefix):
            return httpx.Response(404, json={'error': 'not_found'})

        if self.expire_first_api_call:
            self.expire_first_api_call = False
            self.pan_auth = 'jwt-token-refreshed'
            self.syno_token = 'syno-token-refreshed'
            return httpx.Response(401, json={'error': 'unauthenticated'})

        if headers.get('pan-auth') != self.pan_auth or query.get('pan_auth') != [self.pan_auth]:
            return httpx.Response(401, json={'error': 'invalid_pan_auth'})

        subpath = parsed.path[len(cgi_prefix) :]

        if subpath.startswith('method/patch/drive/v1/files/') and request.method == 'POST':
            file_id = subpath[len('method/patch/drive/v1/files/') :]
            node = self.vfs_nodes.get(file_id)
            if node is None:
                return httpx.Response(404, json={'error': 'file_not_found'})
            old_name = node['name']
            new_name = body['name']
            node['name'] = new_name
            old_real = (node.get('params') or {}).get('RealPath', '')
            if old_real:
                slash_idx = old_real.rfind('/')
                node['params']['RealPath'] = (
                    f'{old_real[: slash_idx + 1]}{new_name}' if slash_idx >= 0 else new_name
                )
            self.rename_calls.append((file_id, old_name, new_name))
            return httpx.Response(200, json={'file': node})

        if subpath.startswith('method/patch/') or subpath.startswith('method/delete/'):
            return httpx.Response(200, json={'rewritten_path': subpath, 'method': request.method})

        if subpath == 'drive/v1/tasks' and request.method == 'GET':
            if query.get('type') == ['user#runner']:
                if not self.logged_in:
                    return httpx.Response(200, json={'tasks': []})
                downloads_json = json.dumps([
                    {
                        'path': '/root',
                        'usage': 1024,
                        'limit': 2048,
                        'is_root_path': True,
                    },
                    {
                        'path': self.default_path,
                        'usage': self.usage_bytes,
                        'limit': self.limit_bytes,
                        'is_root_path': False,
                    },
                ])
                return httpx.Response(
                    200,
                    json={
                        'tasks': [
                            {
                                'id': 'runner_1',
                                'phase': 'PHASE_TYPE_RUNNING',
                                'space': self.space,
                                'params': {
                                    'target': self.space,
                                    'version': '3.21.2',
                                    'downloads': downloads_json,
                                },
                            }
                        ]
                    },
                )
            return httpx.Response(200, json={'tasks': list(self.tasks)})

        if subpath.startswith('drive/v1/files/') and request.method == 'GET':
            file_id = subpath[len('drive/v1/files/') :]
            node = self.vfs_nodes.get(file_id)
            if node is None:
                return httpx.Response(404, json={'error': 'file_not_found'})
            return httpx.Response(200, json=node)

        if subpath == 'drive/v1/files' and request.method == 'GET':
            parent_id = (query.get('parent_id') or [''])[0]
            if parent_id == '':
                return httpx.Response(200, json={'files': list(self.folders)})
            children = list(self.subfolders_by_parent.get(parent_id, []))
            raw_filters = (query.get('filters') or [''])[0]
            if raw_filters and 'drive#folder' in raw_filters:
                children = [item for item in children if item.get('kind') == 'drive#folder']
            return httpx.Response(200, json={'files': children})

        if subpath == 'drive/v1/files' and request.method == 'POST':
            parent_id = body['parent_id']
            name = body['name']
            existing_folders = [
                item
                for item in self.subfolders_by_parent.get(parent_id, [])
                if item.get('kind') == 'drive#folder'
            ]
            parent_node = self.vfs_nodes.get(parent_id)
            parent_real = (
                (parent_node.get('params') or {}).get('RealPath', '')
                if parent_node is not None
                else self.default_path
            ) or self.default_path
            suffix = len(existing_folders) + 1
            new_id = f'sub_{suffix}' if parent_id == 'folder_root_default' else f'sub_{parent_id}_{suffix}'
            real_path = f"{parent_real.rstrip('/')}/{name}"
            folder_obj = self.add_vfs_folder(new_id, parent_id, name, real_path)
            return httpx.Response(200, json={'file': folder_obj})

        if subpath == 'device/download_path' and request.method == 'POST':
            self.download_path_calls.append(body['file_id'])
            return httpx.Response(200, json={'ok': True})

        if subpath == 'drive/v1/resource/list' and request.method == 'POST':
            magnet = body['urls']
            if magnet in self.preview_error_magnets:
                return httpx.Response(504, json={'error': 'timeout'})
            resources = self.resources_by_magnet.get(magnet, [])
            return httpx.Response(200, json={'list': {'resources': resources}})

        if subpath == 'drive/v1/task' and request.method == 'POST':
            if self.daily_limit_reached:
                return httpx.Response(
                    400,
                    json={'error': 'task_daily_create_limit', 'error_description': 'daily limit'},
                )
            task_id = f'xl_task_{len(self.tasks) + 1}'
            parent_folder_id = body['params']['parent_folder_id']
            parent_node = self.vfs_nodes.get(parent_folder_id)
            real_path = (
                parent_node['params']['RealPath'] if parent_node is not None else self.default_path
            )
            created = {
                'id': task_id,
                'name': body['name'],
                'file_name': body['file_name'],
                'file_size': body['file_size'],
                'phase': 'PHASE_TYPE_PENDING',
                'progress': 0,
                'space': body['space'],
                'params': {
                    **body['params'],
                    'real_path': real_path,
                    'speed': '0',
                },
            }
            self.tasks.insert(0, created)
            return httpx.Response(200, json={'task': created})

        return httpx.Response(404, json={'error': f'unhandled:{subpath}'})


def _csrf_headers(client: TestClient, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers: dict[str, str] = {}
    for name, value in client.cookies.items():
        if name != COOKIE_NAME:
            headers['X-CSRF-Token'] = value
            break
    if extra:
        headers.update(extra)
    return headers


def _make_sample_image(path: Path) -> Path:
    img = Image.new('RGB', (256, 256), color=(64, 128, 192))
    img.save(path, format='JPEG')
    return path


@pytest.fixture()
def xunlei_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / 'platform_data'
    media_dir = tmp_path / 'media'
    media_dir.mkdir(parents=True, exist_ok=True)
    db_path = tmp_path / 'test_xunlei.db'

    monkeypatch.setenv('PLATFORM_DATA_DIR', str(data_dir))
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{db_path.as_posix()}')
    monkeypatch.setenv('ALLOWED_MEDIA_ROOTS', str(media_dir))
    monkeypatch.setenv('INGEST_API_KEY', 'test-ingest-secret')
    monkeypatch.setenv('AUTO_CREATE_TABLES', 'true')
    monkeypatch.setenv('XUNLEI_URL', 'http://xunlei.mock:5055')
    monkeypatch.setenv('XUNLEI_MIN_VIDEO_MB', '50')
    monkeypatch.setenv('XUNLEI_DEFAULT_SUBFOLDER', 'true')

    clear_settings_cache()
    clear_xunlei_token_cache()
    configure_engine()

    fake_server = FakeXunleiServer()
    mock_transport = httpx.MockTransport(fake_server.handler)

    def _override_client() -> XunleiClient | None:
        from platform_app.config import get_settings

        cfg = get_settings()
        if not (cfg.xunlei_url or '').strip():
            return None
        return XunleiClient(
            cfg.xunlei_url,
            download_path=cfg.xunlei_download_path,
            timeout_seconds=cfg.xunlei_timeout_seconds,
            transport=mock_transport,
        )

    app.dependency_overrides[get_xunlei_client_optional] = _override_client

    try:
        with TestClient(app) as client:
            res = client.post(
                '/api/v1/auth/setup',
                json={'username': 'admin', 'password': 'super-secure-password-123'},
            )
            assert res.status_code == 201
            yield client, fake_server, media_dir
    finally:
        app.dependency_overrides.pop(get_xunlei_client_optional, None)
        clear_xunlei_token_cache()
        clear_settings_cache()


def _ingest_item(
    client: TestClient,
    media_dir: Path,
    *,
    idx: int,
    title: str,
    info_hash: str,
    magnet_uri: str | None = None,
) -> dict[str, Any]:
    image_path = _make_sample_image(media_dir / f'sample_{idx}.jpg')
    magnet = magnet_uri if magnet_uri is not None else f'magnet:?xt=urn:btih:{info_hash}&dn=video_{idx}'
    resp = client.post(
        '/api/v1/ingest/content',
        headers={'X-Ingest-Key': 'test-ingest-secret'},
        json={
            'source_url': f'https://example.invalid/post/{idx}',
            'title_raw': title,
            'title_clean': title,
            'magnet_uri': magnet,
            'info_hash': info_hash,
            'media': [{'source_path': str(image_path), 'ordinal': 1}],
        },
    )
    assert resp.status_code == 201, resp.text
    return resp.json()['content']


def test_xunlei_client_protocol_tokens_cache_refresh_and_method_rewrite():
    clear_xunlei_token_cache()
    server = FakeXunleiServer()
    transport = httpx.MockTransport(server.handler)
    client = XunleiClient('http://xunlei.mock:5055/', transport=transport)

    runner = client.discover_runner()
    assert runner.logged_in is True
    assert runner.space == 'device_id#5326af94demo'
    assert runner.root_folder_id == 'folder_root_default'
    assert runner.free_bytes == (500 - 100) * 1024 * MB
    assert server.token_fetches == 1

    # Second call reuses 180s cached tokens without hitting index.cgi again.
    client.list_download_tasks(runner.space)
    assert server.token_fetches == 1

    # Verify list parameter doseq=True on drive/v1/files
    files_req = next(req for req in server.recorded_requests if req[1].endswith('/drive/v1/files'))
    assert files_req[2]['with'] == ['withCategoryDiskMountPath', 'withCategoryDownloadPath']
    assert files_req[2]['device_space'] == ['']
    assert files_req[3]['x-syno-token'] == 'syno-token-initial'

    # 401 triggers automatic single token refresh + retry
    server.expire_first_api_call = True
    patch_res = client._request('drive/v1/tasks/demo?foo=bar', method='PATCH', json_body={'phase': 'pause'})
    assert server.token_fetches == 2
    assert patch_res == {
        'rewritten_path': 'method/patch/drive/v1/tasks/demo',
        'method': 'POST',
    }


def test_xunlei_status_states_and_silent_sync(xunlei_env, monkeypatch: pytest.MonkeyPatch):
    client, server, media_dir = xunlei_env
    content = _ingest_item(client, media_dir, idx=1, title='状态同步影片', info_hash=HASH_1)

    # 1) Unconfigured URL -> HTTP 200 configured=False
    monkeypatch.setenv('XUNLEI_URL', '   ')
    clear_settings_cache()
    unconf = client.get('/api/v1/xunlei/status')
    assert unconf.status_code == 200
    assert unconf.json()['configured'] is False
    assert 'XUNLEI_URL' in unconf.json()['detail']

    # Restore URL
    monkeypatch.setenv('XUNLEI_URL', 'http://xunlei.mock:5055')
    clear_settings_cache()

    # 2) Unreachable -> HTTP 200 reachable=False
    server.reachable = False
    down = client.get('/api/v1/xunlei/status')
    assert down.status_code == 200
    assert down.json()['configured'] is True
    assert down.json()['reachable'] is False
    assert down.json()['logged_in'] is False

    # 3) Reachable but not logged in -> HTTP 200 logged_in=False
    server.reachable = True
    server.logged_in = False
    unlogged = client.get('/api/v1/xunlei/status')
    assert unlogged.status_code == 200
    assert unlogged.json()['reachable'] is True
    assert unlogged.json()['logged_in'] is False

    # 4) Healthy + existing remote task matched by info_hash during silent status sync
    server.logged_in = True
    server.tasks = [
        {
            'id': 'remote_1',
            'file_id': 'fid_remote_1',
            'name': '状态同步影片',
            'file_size': str(2000 * MB),
            'phase': 'PHASE_TYPE_COMPLETE',
            'progress': 100,
            'params': {
                'url': f'magnet:?xt=urn:btih:{HASH_1.upper()}',
                'real_path': '/home/lcg/thunder/downloads/状态同步影片',
            },
        }
    ]
    healthy = client.get('/api/v1/xunlei/status')
    assert healthy.status_code == 200
    body = healthy.json()
    assert body['reachable'] is True
    assert body['logged_in'] is True
    assert body['completed_tasks_count'] == 1
    assert body['default_download_path'] == '/home/lcg/thunder/downloads/'

    detail = client.get(f"/api/v1/contents/{content['id']}").json()
    assert detail['download'] is not None
    assert detail['download']['phase'] == 'complete'
    assert detail['download']['xunlei_task_id'] == 'remote_1'
    # Externally auto-claimed task defaults to rename_status='disabled' so we don't rename without user consent
    assert detail['download']['rename_videos'] is False
    assert detail['download']['rename_status'] == 'disabled'


def test_preview_download_dedup_idempotency_auto_rename_and_secondary_rename(xunlei_env):
    client, server, media_dir = xunlei_env
    content = _ingest_item(
        client,
        media_dir,
        idx=10,
        title='[高清] 番号-001 特别篇: 终章...',
        info_hash=HASH_1,
    )
    magnet = content['magnet_uri']
    server.resources_by_magnet[magnet] = [
        {
            'id': 'root',
            'name': 'RAW_TORRENT_FOLDER',
            'is_dir': True,
            'dir': {
                'resources': [
                    {
                        'id': 'root.0',
                        'name': '澳门赌场荷官在线宣传.mp4',
                        'file_size': 30 * MB,
                    },
                    {
                        'id': 'root.1',
                        'name': '论坛最新地址.url',
                        'file_index': 1,
                        'file_size': 512,
                    },
                    {
                        'id': 'root.2',
                        'name': 'MAIN_FEATURE.MP4',
                        'file_index': 2,
                        'file_size': 1500 * MB,
                    },
                ]
            },
        }
    ]

    # Preview magnet
    preview_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/preview",
        headers=_csrf_headers(client),
    )
    assert preview_resp.status_code == 200, preview_resp.text
    preview = preview_resp.json()
    assert preview['resolved'] is True
    assert preview['suggested_archive_name'] == '[高清] 番号-001 特别篇 终章'
    assert preview['stats']['total_files'] == 3
    assert preview['stats']['main_video_count'] == 1
    assert preview['stats']['promo_video_count'] == 1
    assert preview['stats']['junk_count'] == 1
    recommended = [f['file_index'] for f in preview['files'] if f['recommended']]
    assert recommended == [2]

    # Empty selected_file_indexes -> 422
    empty_sel = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'selected_file_indexes': []},
    )
    assert empty_sel.status_code == 422

    # Create download with subfolder + Idempotency-Key
    idem_headers = _csrf_headers(client, {'Idempotency-Key': 'dl-idem-001'})
    dl_payload = {
        'archive_name': '[高清] 番号-001 特别篇: 终章...',
        'create_subfolder': True,
        'selected_file_indexes': [2],
        'allow_duplicate': False,
    }
    dl_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=idem_headers,
        json=dl_payload,
    )
    assert dl_resp.status_code == 200, dl_resp.text
    dl_data = dl_resp.json()
    assert dl_data['created'] is True
    assert dl_data['deduplicated'] is False
    assert dl_data['download']['archive_name'] == '[高清] 番号-001 特别篇 终章'
    assert dl_data['download']['target_path'] == '/home/lcg/thunder/downloads/[高清] 番号-001 特别篇 终章'
    assert dl_data['download']['sub_file_index'] == '2'
    assert dl_data['download']['total_bytes'] == 1500 * MB
    assert dl_data['download']['rename_videos'] is True
    assert dl_data['download']['rename_status'] == 'waiting'
    assert dl_data['download']['selected_files'][0]['target_name'] == '[高清] 番号-001 特别篇 终章.mp4'
    assert dl_data['content']['current_label'] is None
    assert len(server.tasks) == 1
    assert server.tasks[0]['name'] == '[高清] 番号-001 特别篇 终章'
    assert server.tasks[0]['params']['sub_file_index'] == '2'
    assert server.tasks[0]['params']['total_file_count'] == '3'
    assert server.download_path_calls == ['sub_1']

    # Verify push_xunlei event was recorded and current_label was untouched
    from platform_app.database import SessionLocal

    with SessionLocal() as db:
        events = list(
            db.scalars(
                select(ViewEvent).where(
                    ViewEvent.content_id == content['id'],
                    ViewEvent.event_type == 'push_xunlei',
                )
            ).all()
        )
        assert len(events) == 1
        db_content = db.get(ContentItem, content['id'])
        assert db_content is not None and db_content.current_label is None

    # Replay with same Idempotency-Key -> exact cached response, no extra Xunlei task
    replay_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=idem_headers,
        json=dl_payload,
    )
    assert replay_resp.status_code == 200
    assert replay_resp.json()['created'] is True
    assert len(server.tasks) == 1

    # Reusing same Idempotency-Key with different payload -> 409
    conflict_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=idem_headers,
        json={**dl_payload, 'create_subfolder': False},
    )
    assert conflict_resp.status_code == 409

    # Second click without Idempotency-Key & allow_duplicate=False -> deduplicated=True
    dedup_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json=dl_payload,
    )
    assert dedup_resp.status_code == 200
    assert dedup_resp.json()['created'] is False
    assert dedup_resp.json()['deduplicated'] is True
    assert len(server.tasks) == 1

    # Force duplicate with allow_duplicate=True reuses existing subfolder instead of recreating
    force_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={**dl_payload, 'allow_duplicate': True},
    )
    assert force_resp.status_code == 200
    assert force_resp.json()['created'] is True
    assert len(server.tasks) == 2
    assert len([
        item
        for item in server.subfolders_by_parent['folder_root_default']
        if item.get('kind') == 'drive#folder'
    ]) == 1

    # Test download_filter: active -> complete -> unwatched_complete -> watched
    active_list = client.get('/api/v1/contents', params={'download_filter': 'active'}).json()
    assert [item['id'] for item in active_list['items']] == [content['id']]

    # Simulate BT completion on Xunlei VFS: nested torrent root -> CD1 -> MAIN_FEATURE.MP4 + .xltd + .url
    base_dir = '/home/lcg/thunder/downloads/[高清] 番号-001 特别篇 终章'
    server.add_vfs_folder('vfs_task_root', 'sub_1', 'RAW_TORRENT_FOLDER', f'{base_dir}/RAW_TORRENT_FOLDER')
    server.add_vfs_folder('vfs_cd1', 'vfs_task_root', 'CD1', f'{base_dir}/RAW_TORRENT_FOLDER/CD1')
    server.add_vfs_file(
        'vfs_leaf_video',
        'vfs_cd1',
        'MAIN_FEATURE.MP4',
        1500 * MB,
        f'{base_dir}/RAW_TORRENT_FOLDER/CD1/MAIN_FEATURE.MP4',
    )
    server.add_vfs_file(
        'vfs_temp_xltd',
        'vfs_cd1',
        'stale.mp4.xltd',
        1024,
        f'{base_dir}/RAW_TORRENT_FOLDER/CD1/stale.mp4.xltd',
    )
    server.add_vfs_file(
        'vfs_junk_url',
        'vfs_task_root',
        '论坛最新地址.url',
        512,
        f'{base_dir}/RAW_TORRENT_FOLDER/论坛最新地址.url',
    )
    server.tasks[0]['phase'] = 'PHASE_TYPE_COMPLETE'
    server.tasks[0]['progress'] = 100
    server.tasks[0]['file_id'] = 'vfs_task_root'

    sync_resp = client.post('/api/v1/xunlei/sync', headers=_csrf_headers(client))
    assert sync_resp.status_code == 200
    sync_body = sync_resp.json()
    assert sync_body['synced_records'] == 1
    assert sync_body['completed_count'] >= 1
    assert sync_body['renamed_count'] == 1
    assert server.rename_calls == [
        ('vfs_leaf_video', 'MAIN_FEATURE.MP4', '[高清] 番号-001 特别篇 终章.mp4')
    ]
    assert server.vfs_nodes['vfs_leaf_video']['name'] == '[高清] 番号-001 特别篇 终章.mp4'

    after_sync_detail = client.get(f"/api/v1/contents/{content['id']}").json()
    assert after_sync_detail['download']['rename_status'] == 'renamed'
    assert after_sync_detail['download']['renamed_files'] == [
        {
            'file_id': 'vfs_leaf_video',
            'old_name': 'MAIN_FEATURE.MP4',
            'new_name': '[高清] 番号-001 特别篇 终章.mp4',
            'real_path': f'{base_dir}/RAW_TORRENT_FOLDER/CD1/[高清] 番号-001 特别篇 终章.mp4',
        }
    ]

    # Secondary manual rename: renames the ALREADY renamed .mp4 to a brand new title!
    second_rename = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/rename",
        headers=_csrf_headers(client),
        json={'archive_name': '导演剪辑珍藏版: 终章.avi'},
    )
    assert second_rename.status_code == 200, second_rename.text
    second_body = second_rename.json()
    assert second_body['renamed'] is True
    assert second_body['rename_status'] == 'renamed'
    assert second_body['renamed_files'][0]['old_name'] == '[高清] 番号-001 特别篇 终章.mp4'
    assert second_body['renamed_files'][0]['new_name'] == '导演剪辑珍藏版 终章.mp4'
    assert server.vfs_nodes['vfs_leaf_video']['name'] == '导演剪辑珍藏版 终章.mp4'

    complete_list = client.get('/api/v1/contents', params={'download_filter': 'complete'}).json()
    assert [item['id'] for item in complete_list['items']] == [content['id']]

    unwatched_complete = client.get(
        '/api/v1/contents',
        params={'download_filter': 'unwatched_complete'},
    ).json()
    assert [item['id'] for item in unwatched_complete['items']] == [content['id']]

    # Mark content watched -> disappears from unwatched_complete, stays in complete & any
    watch_resp = client.put(
        f"/api/v1/contents/{content['id']}/watched",
        headers=_csrf_headers(client),
        json={'watched': True},
    )
    assert watch_resp.status_code == 200

    unwatched_after = client.get(
        '/api/v1/contents',
        params={'download_filter': 'unwatched_complete'},
    ).json()
    assert unwatched_after['items'] == []

    complete_after = client.get(
        '/api/v1/contents',
        params={'download_filter': 'complete', 'watched': 'true'},
    ).json()
    assert [item['id'] for item in complete_after['items']] == [content['id']]

    invalid_filter = client.get('/api/v1/contents', params={'download_filter': 'bogus'})
    assert invalid_filter.status_code == 422


def test_cold_magnet_fallback_no_subfolder_daily_limit_and_events(xunlei_env):
    client, server, media_dir = xunlei_env
    cold_content = _ingest_item(client, media_dir, idx=20, title='冷门资源合集', info_hash=HASH_2)
    single_content = _ingest_item(client, media_dir, idx=21, title='单文件直存测试', info_hash=HASH_3)

    # Cold magnet timeout/unresolved returns HTTP 200 with resolved=False (not 500!)
    server.preview_error_magnets.add(cold_content['magnet_uri'])
    preview_resp = client.post(
        f"/api/v1/contents/{cold_content['id']}/xunlei/preview",
        headers=_csrf_headers(client),
    )
    assert preview_resp.status_code == 200
    assert preview_resp.json()['resolved'] is False
    assert preview_resp.json()['fallback_reason'] != ''

    # Whole-pack fallback push (selected_file_indexes=None)
    whole_resp = client.post(
        f"/api/v1/contents/{cold_content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'create_subfolder': True, 'selected_file_indexes': None},
    )
    assert whole_resp.status_code == 200
    assert whole_resp.json()['download']['sub_file_index'] == ''
    assert 'sub_file_index' not in server.tasks[0]['params']

    # Single video with create_subfolder=False appends video extension to task_name
    server.resources_by_magnet[single_content['magnet_uri']] = [
        {
            'id': 'single.0',
            'name': 'raw_stream.mkv',
            'file_size': 800 * MB,
        }
    ]
    no_sub_resp = client.post(
        f"/api/v1/contents/{single_content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'archive_name': '单文件直存测试', 'create_subfolder': False, 'selected_file_indexes': [0]},
    )
    assert no_sub_resp.status_code == 200
    assert server.tasks[0]['name'] == '单文件直存测试.mkv'
    assert server.tasks[0]['params']['parent_folder_id'] == 'folder_root_default'

    # Daily create limit maps to HTTP 429
    server.daily_limit_reached = True
    limit_resp = client.post(
        f"/api/v1/contents/{single_content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={
            'archive_name': '单文件直存测试',
            'create_subfolder': False,
            'selected_file_indexes': [0],
            'allow_duplicate': True,
        },
    )
    assert limit_resp.status_code == 429
    assert '上限' in limit_resp.json()['detail']

    # EventCreate supports push_xunlei
    ev_resp = client.post(
        f"/api/v1/contents/{single_content['id']}/events",
        headers=_csrf_headers(client),
        json={'event_type': 'push_xunlei'},
    )
    assert ev_resp.status_code == 204


def test_root_folder_safety_guardrail_manual_claim_rename_and_worker_patrol(xunlei_env):
    client, server, media_dir = xunlei_env

    # Place an unrelated bystander movie in the shared root download directory!
    server.add_vfs_file(
        'bystander_fid',
        'folder_root_default',
        'UNRELATED_BYSTANDER.mp4',
        999 * MB,
        '/home/lcg/thunder/downloads/UNRELATED_BYSTANDER.mp4',
    )

    # 1) Safety guardrail: task pushed to public root folder WITHOUT task.file_id must NEVER traverse root!
    root_content = _ingest_item(client, media_dir, idx=31, title='公共根目录安全护栏测试', info_hash=HASH_4)
    server.resources_by_magnet[root_content['magnet_uri']] = [
        {'id': 'r.0', 'name': 'orig.mp4', 'file_size': 999 * MB}
    ]
    dl_root = client.post(
        f"/api/v1/contents/{root_content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'create_subfolder': False, 'selected_file_indexes': [0]},
    )
    assert dl_root.status_code == 200

    # Complete task WITHOUT setting file_id
    server.tasks[0]['phase'] = 'PHASE_TYPE_COMPLETE'
    server.tasks[0]['progress'] = 100
    sync_root = client.post('/api/v1/xunlei/sync', headers=_csrf_headers(client))
    assert sync_root.status_code == 200
    assert sync_root.json()['renamed_count'] == 0
    assert server.vfs_nodes['bystander_fid']['name'] == 'UNRELATED_BYSTANDER.mp4'

    root_detail = client.get(f"/api/v1/contents/{root_content['id']}").json()
    assert root_detail['download']['rename_status'] == 'failed'
    assert '跳过根目录遍历' in root_detail['download']['rename_error']

    # 2) External completed single-file task: manual /xunlei/rename claims by info_hash and renames leaf .mkv
    ext_content = _ingest_item(client, media_dir, idx=32, title='外部手动任务认领重命名', info_hash=HASH_5)
    server.add_vfs_file(
        'ext_single_fid',
        'folder_root_default',
        '092834_ugly_hash.MKV',
        700 * MB,
        '/home/lcg/thunder/downloads/092834_ugly_hash.MKV',
    )
    server.tasks.insert(
        0,
        {
            'id': 'ext_task_99',
            'file_id': 'ext_single_fid',
            'name': '092834_ugly_hash.MKV',
            'file_size': str(700 * MB),
            'phase': 'PHASE_TYPE_COMPLETE',
            'progress': 100,
            'params': {
                'url': f'magnet:?xt=urn:btih:{HASH_5}',
                'real_path': '/home/lcg/thunder/downloads/092834_ugly_hash.MKV',
            },
        },
    )
    manual_res = client.post(
        f"/api/v1/contents/{ext_content['id']}/xunlei/rename",
        headers=_csrf_headers(client),
        json={'archive_name': '手动指定片名.mp4'},
    )
    assert manual_res.status_code == 200, manual_res.text
    manual_body = manual_res.json()
    assert manual_body['renamed'] is True
    # Preserves real .mkv extension despite user typing .mp4!
    assert manual_body['renamed_files'][0]['new_name'] == '手动指定片名.mkv'
    assert server.vfs_nodes['ext_single_fid']['name'] == '手动指定片名.mkv'

    # 3) Worker patrol (_maybe_sync_xunlei) automatically syncs and renames mixed multi-format episodes!
    multi_content = _ingest_item(client, media_dir, idx=33, title='剧集连载合集', info_hash=HASH_6)
    server.resources_by_magnet[multi_content['magnet_uri']] = [
        {
            'id': 'ep_root',
            'name': 'SEASON_PACK',
            'is_dir': True,
            'dir': {
                'resources': [
                    {'id': 'ep.0', 'name': 'ep1_raw.MKV', 'file_index': 0, 'file_size': 600 * MB},
                    {'id': 'ep.1', 'name': 'ep2_raw.AVI', 'file_index': 1, 'file_size': 620 * MB},
                    {'id': 'ep.2', 'name': 'ep3_raw.WMV', 'file_index': 2, 'file_size': 640 * MB},
                    {'id': 'ep.3', 'name': 'ep4_raw.TS', 'file_index': 3, 'file_size': 660 * MB},
                    {'id': 'ep.4', 'name': 'ep5_raw.RMVB', 'file_index': 4, 'file_size': 680 * MB},
                    {
                        'id': 'ep.5',
                        'name': 'ep6_cam.dav',
                        'file_index': 5,
                        'file_size': 700 * MB,
                        'meta': {'mime_type': 'video/x-dav'},
                    },
                ]
            },
        }
    ]
    preview_multi = client.post(
        f"/api/v1/contents/{multi_content['id']}/xunlei/preview",
        headers=_csrf_headers(client),
    )
    assert preview_multi.status_code == 200
    assert preview_multi.json()['stats']['main_video_count'] == 6

    dl_multi = client.post(
        f"/api/v1/contents/{multi_content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={
            'archive_name': '剧集连载合集',
            'create_subfolder': True,
            'selected_file_indexes': [0, 1, 2, 3, 4, 5],
        },
    )
    assert dl_multi.status_code == 200
    multi_task = server.tasks[0]

    # Before completion, calling /xunlei/rename keeps rename_status='waiting'
    wait_rename = client.post(
        f"/api/v1/contents/{multi_content['id']}/xunlei/rename",
        headers=_csrf_headers(client),
        json={'archive_name': '剧集连载精校版'},
    )
    assert wait_rename.status_code == 200
    assert wait_rename.json()['renamed'] is False
    assert wait_rename.json()['rename_status'] == 'waiting'

    # Complete task on Xunlei VFS (including temp .td/.part/.aria2 files that MUST be ignored) and trigger Worker
    pack_dir = '/home/lcg/thunder/downloads/剧集连载合集/SEASON_PACK'
    server.add_vfs_folder('vfs_season_pack', 'sub_1', 'SEASON_PACK', pack_dir)
    server.add_vfs_file('vfs_ep1', 'vfs_season_pack', 'ep1_raw.MKV', 600 * MB, f'{pack_dir}/ep1_raw.MKV')
    server.add_vfs_file('vfs_ep2', 'vfs_season_pack', 'ep2_raw.AVI', 620 * MB, f'{pack_dir}/ep2_raw.AVI')
    server.add_vfs_file('vfs_ep3', 'vfs_season_pack', 'ep3_raw.WMV', 640 * MB, f'{pack_dir}/ep3_raw.WMV')
    server.add_vfs_file('vfs_ep4', 'vfs_season_pack', 'ep4_raw.TS', 660 * MB, f'{pack_dir}/ep4_raw.TS')
    server.add_vfs_file('vfs_ep5', 'vfs_season_pack', 'ep5_raw.RMVB', 680 * MB, f'{pack_dir}/ep5_raw.RMVB')
    server.add_vfs_file(
        'vfs_ep6',
        'vfs_season_pack',
        'ep6_cam.dav',
        700 * MB,
        f'{pack_dir}/ep6_cam.dav',
        mime_type='video/x-dav',
    )
    server.add_vfs_file('vfs_tmp_td', 'vfs_season_pack', 'ep7.mkv.td', 10 * MB, f'{pack_dir}/ep7.mkv.td')
    server.add_vfs_file('vfs_tmp_aria2', 'vfs_season_pack', 'ep7.mkv.aria2', 1024, f'{pack_dir}/ep7.mkv.aria2')
    multi_task['phase'] = 'PHASE_TYPE_COMPLETE'
    multi_task['progress'] = 100
    multi_task['file_id'] = 'vfs_season_pack'

    mock_transport = httpx.MockTransport(server.handler)
    worker = PredictionWorker(
        worker_id='test-xunlei-patrol',
        xunlei_client_factory=lambda: XunleiClient('http://xunlei.mock:5055', transport=mock_transport),
    )
    worker.run_once()

    expected_names = [
        '剧集连载精校版 - 01.mkv',
        '剧集连载精校版 - 02.avi',
        '剧集连载精校版 - 03.wmv',
        '剧集连载精校版 - 04.ts',
        '剧集连载精校版 - 05.rmvb',
        '剧集连载精校版 - 06.dav',
    ]
    assert [
        server.vfs_nodes[fid]['name']
        for fid in ('vfs_ep1', 'vfs_ep2', 'vfs_ep3', 'vfs_ep4', 'vfs_ep5', 'vfs_ep6')
    ] == expected_names
    # Temp files remain untouched
    assert server.vfs_nodes['vfs_tmp_td']['name'] == 'ep7.mkv.td'

    multi_after = client.get(f"/api/v1/contents/{multi_content['id']}").json()
    assert multi_after['download']['rename_status'] == 'renamed'
    assert [item['new_name'] for item in multi_after['download']['renamed_files']] == expected_names


def test_xunlei_custom_download_path_resolution_and_creation(xunlei_env, monkeypatch: pytest.MonkeyPatch):
    client, server, media_dir = xunlei_env
    # Pre-seed /home/lcg/thunder/downloads/ikuai/video/ in fake VFS
    server.add_vfs_folder(
        'folder_ikuai',
        'folder_root_default',
        'ikuai',
        '/home/lcg/thunder/downloads/ikuai/',
    )
    server.add_vfs_folder(
        'folder_ikuai_video',
        'folder_ikuai',
        'video',
        '/home/lcg/thunder/downloads/ikuai/video/',
    )

    monkeypatch.setenv('XUNLEI_DOWNLOAD_PATH', '/home/lcg/thunder/downloads/ikuai/video/')
    clear_settings_cache()

    # 1) Status & preview reflect configured subdirectory
    status_resp = client.get('/api/v1/xunlei/status')
    assert status_resp.status_code == 200
    assert status_resp.json()['default_download_path'] == '/home/lcg/thunder/downloads/ikuai/video/'

    content = _ingest_item(client, media_dir, idx=40, title='自定义目录测试影片', info_hash=HASH_5)
    server.resources_by_magnet[content['magnet_uri']] = [
        {
            'id': 'r0',
            'name': 'feature.mp4',
            'file_index': 0,
            'file_size': 900 * MB,
        }
    ]
    preview_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/preview",
        headers=_csrf_headers(client),
    )
    assert preview_resp.status_code == 200
    assert preview_resp.json()['default_download_path'] == '/home/lcg/thunder/downloads/ikuai/video/'

    # 2) Download with subfolder creates subfolder under folder_ikuai_video
    dl_resp = client.post(
        f"/api/v1/contents/{content['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={
            'archive_name': '自定义目录测试影片',
            'create_subfolder': True,
            'selected_file_indexes': [0],
        },
    )
    assert dl_resp.status_code == 200, dl_resp.text
    assert dl_resp.json()['download']['target_path'] == '/home/lcg/thunder/downloads/ikuai/video/自定义目录测试影片'
    assert server.tasks[0]['params']['parent_folder_id'] == 'sub_folder_ikuai_video_1'

    # 3) Relative XUNLEI_DOWNLOAD_PATH without subfolder downloads directly into folder_ikuai_video
    monkeypatch.setenv('XUNLEI_DOWNLOAD_PATH', 'ikuai/video')
    clear_settings_cache()
    content2 = _ingest_item(client, media_dir, idx=41, title='相对路径直存影片', info_hash=HASH_6)
    server.resources_by_magnet[content2['magnet_uri']] = [
        {
            'id': 'r0',
            'name': 'direct.mp4',
            'file_index': 0,
            'file_size': 700 * MB,
        }
    ]
    dl2_resp = client.post(
        f"/api/v1/contents/{content2['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={
            'archive_name': '相对路径直存影片',
            'create_subfolder': False,
            'selected_file_indexes': [0],
        },
    )
    assert dl2_resp.status_code == 200, dl2_resp.text
    assert server.tasks[0]['params']['parent_folder_id'] == 'folder_ikuai_video'
    assert dl2_resp.json()['download']['target_path'] == '/home/lcg/thunder/downloads/ikuai/video/'

    # 4) Missing nested path: status does NOT create it, download auto-creates it
    monkeypatch.setenv('XUNLEI_DOWNLOAD_PATH', '/home/lcg/thunder/downloads/ikuai/new_bucket')
    clear_settings_cache()
    status_missing = client.get('/api/v1/xunlei/status')
    assert status_missing.status_code == 200
    assert status_missing.json()['default_download_path'] == '/home/lcg/thunder/downloads/ikuai/new_bucket/'
    assert all(f['name'] != 'new_bucket' for f in server.subfolders_by_parent['folder_ikuai'])

    dl3_resp = client.post(
        f"/api/v1/contents/{content2['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={
            'archive_name': '自动建目录测试',
            'create_subfolder': False,
            'selected_file_indexes': [0],
            'allow_duplicate': True,
        },
    )
    assert dl3_resp.status_code == 200, dl3_resp.text
    assert any(f['name'] == 'new_bucket' for f in server.subfolders_by_parent['folder_ikuai'])
    assert dl3_resp.json()['download']['target_path'] == '/home/lcg/thunder/downloads/ikuai/new_bucket'

    # 5) Path outside mounted root or containing '..' fails safely
    monkeypatch.setenv('XUNLEI_DOWNLOAD_PATH', '/outside/unmounted/dir')
    clear_settings_cache()
    bad_status = client.get('/api/v1/xunlei/status')
    assert bad_status.status_code == 200
    assert '不在迅雷已挂载下载目录下' in bad_status.json()['detail']
    bad_dl = client.post(
        f"/api/v1/contents/{content2['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'archive_name': 'x', 'create_subfolder': False, 'allow_duplicate': True},
    )
    assert bad_dl.status_code == 503

    monkeypatch.setenv('XUNLEI_DOWNLOAD_PATH', 'ikuai/../escape')
    clear_settings_cache()
    dotdot_dl = client.post(
        f"/api/v1/contents/{content2['id']}/xunlei/download",
        headers=_csrf_headers(client),
        json={'archive_name': 'x', 'create_subfolder': False, 'allow_duplicate': True},
    )
    assert dotdot_dl.status_code == 503
