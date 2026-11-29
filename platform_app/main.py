from contextlib import asynccontextmanager
import inspect
from pathlib import Path
import re
import secrets
import tempfile
import threading
import time

import anyio
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import exists, func, or_, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from . import candidates as candidates_module
from .auth import (
    COOKIE_NAME,
    check_login_rate_limit,
    clear_login_failures,
    clear_session_cookies,
    create_session,
    enforce_csrf,
    ensure_csrf_cookie,
    password_hash,
    record_login_failure,
    request_body_hash,
    require_user,
)
from .candidates import import_candidate
from .config import get_settings
from .database import configure_engine, get_session
from .domain.labels import LabelConflictError, apply_label, undo_label
from .domain.search import parse_search_tokens
from .model_manager import ModelManager
from .models import (
    AuthSession,
    ContentItem,
    Job,
    LabelEvent,
    MediaAsset,
    ModelVersion,
    Prediction,
    SnapshotLabelEvent,
    TrainingSnapshot,
    User,
    ViewEvent,
    WorkerHeartbeat,
    XunleiDownload,
    utcnow,
)
from .schemas import (
    CandidateComparison,
    ContentPage,
    ContentRead,
    EventCreate,
    IngestContent,
    IngestResult,
    JobRead,
    JobStatsRead,
    LabelCreate,
    LabelEventRead,
    LabelResultRead,
    LoginRequest,
    ModelRead,
    ModelRegister,
    OnlinePredictResult,
    RequeueRequest,
    RequeueResult,
    SessionRead,
    SetupAdmin,
    TrainingSnapshotCreate,
    TrainingSnapshotRead,
    TrainingStatusRead,
    WatchedUpdate,
    XunleiDownloadCreate,
    XunleiDownloadResult,
    XunleiHealthRead,
    XunleiPreviewRead,
    XunleiRenameRequest,
    XunleiRenameResult,
    XunleiSyncResult,
)
from .services import (
    build_content_key_and_group,
    active_model_version,
    content_query,
    content_read,
    feed_contents,
    get_idempotent_response,
    labeled_at_map,
    make_cursor,
    make_score_cursor,
    make_time_cursor,
    maybe_queue_training_snapshot,
    parse_cursor,
    parse_score_cursor,
    queue_prediction_job,
    queue_missing_predictions_for_model,
    requeue_predictions_for_model,
    save_idempotent_response,
    set_content_watched,
    validate_media_path,
    watched_content_ids,
    watched_exists_clause,
)
from .training import create_snapshot
from .xunlei_client import XunleiClient
from .xunlei_service import (
    create_content_download,
    get_xunlei_client_optional,
    get_xunlei_status,
    preview_content_magnet,
    rename_content_download,
    sync_xunlei_tasks,
)


_web_model_manager = ModelManager()
_web_predict_lock = threading.Lock()
ONLINE_PREDICT_ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.gif', '.webp'}
ONLINE_PREDICT_MAX_FILES = 8
ONLINE_PREDICT_MAX_FILE_BYTES = 10 * 1024 * 1024
ONLINE_PREDICT_MAX_TOTAL_BYTES = 32 * 1024 * 1024
ONLINE_PREDICT_CHUNK_BYTES = 64 * 1024
ARTIFACT_MEDIA_TYPES = {
    '.csv': 'text/csv',
    '.json': 'application/json',
    '.png': 'image/png',
    '.pth': 'application/octet-stream',
}


def _safe_filename_token(raw: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '_', raw).strip('_') or 'model'


def _metric_float(metrics: dict | None, key: str) -> float | None:
    if not isinstance(metrics, dict):
        return None
    val = metrics.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    val_split = metrics.get('validation')
    if isinstance(val_split, dict):
        nested = val_split.get(key)
        if isinstance(nested, (int, float)) and not isinstance(nested, bool):
            return float(nested)
    return None


def _run_web_prediction(
    session: Session,
    saved_paths: list[Path],
    title: str,
    version: str | None,
) -> OnlinePredictResult:
    with _web_predict_lock:
        if version:
            model, predictor = _web_model_manager.load_version(session, version)
        else:
            model, predictor = _web_model_manager.load_active(session)
        if hasattr(predictor, 'predict_from_paths'):
            result = predictor.predict_from_paths(saved_paths, title)
        else:
            result = predictor.predict(str(saved_paths[0].parent), title)
        temperature = float(getattr(predictor, 'temperature', model.temperature))
        metrics_bias = (
            (model.metrics or {}).get('calibration_bias', 0.0)
            if isinstance(model.metrics, dict)
            else 0.0
        )
        calibration_bias = float(
            getattr(predictor, 'calibration_bias', metrics_bias if metrics_bias is not None else 0.0)
        )
        threshold = float(
            result.get('decision_threshold', getattr(predictor, 'decision_threshold', model.decision_threshold))
        )
        prob = float(result['probability'])
        pred = int(result.get('prediction', 1 if prob >= threshold else 0))
        label = str(result.get('label', '好看' if pred == 1 else '不好看'))
        confidence = float(result.get('confidence', prob if pred == 1 else (1.0 - prob)))
        return OnlinePredictResult(
            probability=prob,
            prediction=pred,
            label=label,
            confidence=confidence,
            decision_threshold=threshold,
            temperature=temperature,
            calibration_bias=calibration_bias,
            model_version=model.version,
        )


def _run_startup_migrations() -> None:
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[1]
    command.upgrade(Config(str(root / 'alembic.ini')), 'head')


@asynccontextmanager
async def lifespan(_app: FastAPI):
    configure_engine()
    if get_settings().auto_create_tables:
        _run_startup_migrations()
    from .database import SessionLocal
    from .default_model import ensure_default_model

    with SessionLocal() as session:
        ensure_default_model(session)
    yield


app = FastAPI(title='个人偏好平台 API', version='0.2.0', lifespan=lifespan)


SQLITE_WRITE_MAX_ATTEMPTS = 3
SQLITE_WRITE_RETRY_BASE_SECONDS = 0.05


def _is_sqlite_locked_error(exc: OperationalError) -> bool:
    message = str(exc).lower()
    return 'locked' in message or 'busy' in message


def _begin_sqlite_write(session: Session) -> None:
    if session.get_bind().dialect.name != 'sqlite':
        return
    session.rollback()
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        try:
            session.connection().exec_driver_sql('BEGIN IMMEDIATE')
            return
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)


def get_content_or_404(session: Session, content_id: str) -> ContentItem:
    content = session.scalar(content_query().where(ContentItem.id == content_id))
    if content is None:
        raise HTTPException(status_code=404, detail='内容不存在')
    return content


@app.post('/api/v1/auth/setup', response_model=SessionRead, status_code=201)
def setup_admin(payload: SetupAdmin, response: Response, session: Session = Depends(get_session)):
    if session.scalar(select(User.id).limit(1)) is not None:
        raise HTTPException(status_code=409, detail='管理员账户已初始化')
    user = User(username=payload.username, password_hash=password_hash.hash(payload.password))
    session.add(user)
    session.flush()
    create_session(session, user, response)
    return SessionRead(username=user.username)


@app.post('/api/v1/auth/login', response_model=SessionRead)
def login(payload: LoginRequest, response: Response, session: Session = Depends(get_session)):
    check_login_rate_limit(payload.username)
    user = session.scalar(select(User).where(User.username == payload.username))
    if user is None or not user.is_active or not password_hash.verify(payload.password, user.password_hash):
        record_login_failure(payload.username)
        raise HTTPException(status_code=401, detail='用户名或密码错误')
    clear_login_failures(payload.username)
    create_session(session, user, response)
    return SessionRead(username=user.username)


@app.post('/api/v1/auth/logout', status_code=204)
def logout(
    response: Response,
    user: User = Depends(require_user),
    session: Session = Depends(get_session),
    _: None = Depends(enforce_csrf),
):
    user_id = user.id
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        _begin_sqlite_write(session)
        try:
            sessions = session.scalars(select(AuthSession).where(AuthSession.user_id == user_id)).all()
            for auth_session in sessions:
                session.delete(auth_session)
            session.commit()
            break
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)
    clear_session_cookies(response)
    return None


@app.get('/api/v1/auth/session', response_model=SessionRead)
def auth_session(request: Request, response: Response, user: User = Depends(require_user)):
    ensure_csrf_cookie(request, response)
    return SessionRead(username=user.username)


@app.get('/health/live')
def health_live():
    return {'status': 'ok'}


@app.get('/health/ready')
def health_ready(session: Session = Depends(get_session)):
    session.execute(select(ContentItem.id).limit(1))
    return {'status': 'ready'}


@app.get('/health/worker')
def health_worker(session: Session = Depends(get_session)):
    rows = session.scalars(select(WorkerHeartbeat).order_by(WorkerHeartbeat.last_seen_at.desc()).limit(5)).all()
    return {
        'workers': [
            {
                'worker_id': row.worker_id,
                'model_version': row.model_version,
                'last_seen_at': row.last_seen_at.isoformat(),
            }
            for row in rows
        ]
    }


@app.post('/api/v1/ingest/content', response_model=IngestResult, status_code=201)
def ingest_content(
    payload: IngestContent,
    x_ingest_key: str = Header(default='', alias='X-Ingest-Key'),
    session: Session = Depends(get_session),
):
    settings = get_settings()
    if not settings.ingest_api_key:
        raise HTTPException(status_code=503, detail='爬虫入库密钥尚未配置')
    if not secrets.compare_digest(x_ingest_key, settings.ingest_api_key):
        raise HTTPException(status_code=401, detail='无效的爬虫入库密钥')
    content_key, group_id, magnet, info_hash = build_content_key_and_group(payload)
    existing = session.scalar(content_query().where(ContentItem.content_key == content_key))
    if existing:
        existing.title_raw = payload.title_raw or existing.title_raw
        existing.title_clean = payload.title_clean or existing.title_clean
        existing.source_url = payload.source_url or existing.source_url
        existing.magnet_uri = magnet or existing.magnet_uri
        existing.info_hash = info_hash or existing.info_hash
        session.commit()
        return IngestResult(
            content_id=existing.id,
            created=False,
            duplicate=True,
            prediction_job_id=None,
            content=content_read(get_content_or_404(session, existing.id), active_model_version(session)),
        )

    inspected = []
    for input_item in payload.media:
        path, meta = validate_media_path(input_item.source_path, inspect=True)
        inspected.append((input_item, path, meta))

    content = ContentItem(
        content_key=content_key,
        content_group_id=group_id,
        source=payload.source,
        source_url=payload.source_url,
        title_raw=payload.title_raw,
        title_clean=payload.title_clean,
        magnet_uri=magnet,
        info_hash=info_hash,
    )
    session.add(content)
    session.flush()
    for input_item, path, meta in inspected:
        session.add(MediaAsset(
            content_id=content.id,
            source_path=str(path),
            ordinal=input_item.ordinal,
            mime_type=meta['mime_type'] if meta else 'image/jpeg',
            file_size=meta['file_size'] if meta else path.stat().st_size,
            width=meta['width'] if meta else None,
            height=meta['height'] if meta else None,
            sha256=meta['sha256'] if meta else '',
        ))
    job = queue_prediction_job(session, content)
    session.commit()
    refreshed = get_content_or_404(session, content.id)
    return IngestResult(
        content_id=refreshed.id,
        created=True,
        duplicate=False,
        prediction_job_id=job.id,
        content=content_read(refreshed, active_model_version(session)),
    )


@app.get('/api/v1/contents', response_model=ContentPage)
def list_contents(
    label: int | None = None,
    unlabeled: bool = False,
    watched: bool = False,
    status: str | None = None,
    download_filter: str | None = None,
    q: str | None = None,
    limit: int = 24,
    cursor: str | None = None,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    if download_filter is not None and download_filter not in {
        'any',
        'complete',
        'unwatched_complete',
        'active',
    }:
        raise HTTPException(status_code=422, detail='不支持的下载筛选条件')
    limit = min(max(limit, 1), 100)
    # 喜欢/不喜欢：最近标注优先；全部：模型分；未标注/已看过：入库时间
    sort_by_label_time = label in (0, 1) and not unlabeled and not watched
    sort_by_score = not unlabeled and not watched and not sort_by_label_time
    model_version = active_model_version(session)
    score_expr = None
    time_expr = ContentItem.created_at

    if sort_by_score:
        latest_prob = (
            select(Prediction.probability)
            .where(Prediction.content_id == ContentItem.id)
            .where(Prediction.model_version == model_version)
            .order_by(Prediction.created_at.desc())
            .limit(1)
            .scalar_subquery()
        )
        score_expr = func.coalesce(latest_prob, -1.0)
        query = content_query().order_by(score_expr.desc(), ContentItem.id.desc())
    elif sort_by_label_time:
        latest_label_at = (
            select(func.max(LabelEvent.created_at))
            .where(LabelEvent.content_id == ContentItem.id)
            .where(LabelEvent.label == label)
            .where(LabelEvent.source != 'undo')
            .scalar_subquery()
        )
        time_expr = func.coalesce(latest_label_at, ContentItem.updated_at, ContentItem.created_at)
        query = content_query().order_by(time_expr.desc(), ContentItem.id.desc())
    else:
        query = content_query().order_by(ContentItem.created_at.desc(), ContentItem.id.desc())

    if watched:
        # Permanent archive: any content with a watched event.
        query = query.where(watched_exists_clause())
    elif unlabeled:
        query = query.where(ContentItem.current_label.is_(None))
        query = query.where(~watched_exists_clause())
    elif label in (0, 1):
        query = query.where(ContentItem.current_label == label)
        query = query.where(~watched_exists_clause())
    if status:
        query = query.where(ContentItem.status == status)

    if download_filter == 'any':
        query = query.where(
            exists(select(XunleiDownload.id).where(XunleiDownload.content_id == ContentItem.id))
        )
    elif download_filter == 'complete':
        query = query.where(
            exists(
                select(XunleiDownload.id).where(
                    XunleiDownload.content_id == ContentItem.id,
                    XunleiDownload.phase == 'complete',
                )
            )
        )
    elif download_filter == 'unwatched_complete':
        query = query.where(
            exists(
                select(XunleiDownload.id).where(
                    XunleiDownload.content_id == ContentItem.id,
                    XunleiDownload.phase == 'complete',
                )
            )
        )
        query = query.where(~watched_exists_clause())
    elif download_filter == 'active':
        query = query.where(
            exists(
                select(XunleiDownload.id).where(
                    XunleiDownload.content_id == ContentItem.id,
                    XunleiDownload.phase.in_(('pending', 'running', 'paused')),
                )
            )
        )

    for token in parse_search_tokens(q):
        pattern = f'%{token}%'
        query = query.where(
            or_(
                func.normalize_title(ContentItem.title_clean).like(pattern),
                func.normalize_title(ContentItem.title_raw).like(pattern),
            )
        )

    if cursor:
        if sort_by_score:
            score, content_id = parse_score_cursor(cursor)
            query = query.where(
                (score_expr < score)
                | ((score_expr == score) & (ContentItem.id < content_id))
            )
        else:
            moment, content_id = parse_cursor(cursor)
            query = query.where(
                (time_expr < moment)
                | ((time_expr == moment) & (ContentItem.id < content_id))
            )

    rows = list(session.scalars(query.limit(limit + 1)).all())
    has_more = len(rows) > limit
    page = rows[:limit]
    watched_ids = watched_content_ids(session, [item.id for item in page])
    labeled_times = labeled_at_map(session, page)
    items = [
        content_read(
            item,
            model_version,
            is_watched=item.id in watched_ids,
            labeled_at=labeled_times.get(item.id),
        )
        for item in page
    ]
    if has_more and page:
        if sort_by_score:
            next_cursor = make_score_cursor(page[-1].id, items[-1].probability)
        elif sort_by_label_time:
            last = page[-1]
            labeled_at = session.scalar(
                select(func.max(LabelEvent.created_at)).where(
                    LabelEvent.content_id == last.id,
                    LabelEvent.label == label,
                    LabelEvent.source != 'undo',
                )
            )
            moment = labeled_at or last.updated_at or last.created_at
            next_cursor = make_time_cursor(moment, last.id)
        else:
            next_cursor = make_cursor(page[-1])
    else:
        next_cursor = None
    return ContentPage(items=items, next_cursor=next_cursor)


@app.get('/api/v1/contents/{content_id}', response_model=ContentRead)
def get_content(content_id: str, session: Session = Depends(get_session), _user: User = Depends(require_user)):
    content = get_content_or_404(session, content_id)
    return content_read(
        content,
        active_model_version(session),
        is_watched=content.id in watched_content_ids(session, [content.id]),
        labeled_at=labeled_at_map(session, [content]).get(content.id),
    )


@app.get('/api/v1/contents/{content_id}/media/{media_id}')
def get_media(content_id: str, media_id: str, session: Session = Depends(get_session), _user: User = Depends(require_user)):
    media = session.scalar(select(MediaAsset).where(MediaAsset.id == media_id, MediaAsset.content_id == content_id))
    if media is None:
        raise HTTPException(status_code=404, detail='图片不存在')
    path = Path(media.source_path)
    if not path.is_file():
        try:
            media.status = 'missing'
            session.commit()
        except OperationalError:
            session.rollback()
        raise HTTPException(status_code=410, detail='原始图片已缺失')
    # Prefer real file type over possibly wrong DB mime (legacy import hardcodes image/jpeg).
    suffix = path.suffix.lower()
    mime_by_suffix = {
        '.jpg': 'image/jpeg',
        '.jpeg': 'image/jpeg',
        '.png': 'image/png',
        '.gif': 'image/gif',
        '.webp': 'image/webp',
    }
    media_type = mime_by_suffix.get(suffix) or media.mime_type or 'application/octet-stream'
    # Named files may be mislabeled (.gif that is actually JPEG); sniff magic bytes.
    try:
        with path.open('rb') as source:
            header = source.read(16)
        if header.startswith(b'\xff\xd8\xff'):
            media_type = 'image/jpeg'
        elif header.startswith(b'\x89PNG\r\n\x1a\n'):
            media_type = 'image/png'
        elif header.startswith((b'GIF87a', b'GIF89a')):
            media_type = 'image/gif'
        elif header.startswith(b'RIFF') and header[8:12] == b'WEBP':
            media_type = 'image/webp'
    except OSError:
        pass
    return FileResponse(path, media_type=media_type)


@app.get('/api/v1/feed', response_model=list[ContentRead])
def get_feed(
    mode: str = 'mixed',
    limit: int = 20,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    if mode not in {'mixed', 'score', 'uncertain', 'newest', 'random'}:
        raise HTTPException(status_code=422, detail='不支持的推荐模式')
    limit = min(max(limit, 1), 50)
    model_version = active_model_version(session)
    rows = feed_contents(session, limit, mode)
    watched_ids = watched_content_ids(session, [item.id for item in rows])
    labeled_times = labeled_at_map(session, rows)
    return [
        content_read(
            item,
            model_version,
            is_watched=item.id in watched_ids,
            labeled_at=labeled_times.get(item.id),
        )
        for item in rows
    ]


@app.post('/api/v1/contents/{content_id}/label', response_model=LabelResultRead)
def label_content(
    content_id: str,
    payload: LabelCreate,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
):
    user_id = user.id
    request_hash = request_body_hash({
        'method': 'POST',
        'path': f'/api/v1/contents/{content_id}/label',
        'body': payload.model_dump(),
    })
    legacy_request_hash = request_body_hash(payload.model_dump())
    if idempotency_key:
        existing = get_idempotent_response(
            session,
            user_id,
            idempotency_key,
            request_hash,
            legacy_request_hash=legacy_request_hash,
            resource_id=content_id,
        )
        if existing:
            return LabelResultRead.model_validate(existing.response_body)

    result: LabelResultRead | None = None
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        _begin_sqlite_write(session)
        try:
            if idempotency_key:
                existing = get_idempotent_response(
                    session,
                    user_id,
                    idempotency_key,
                    request_hash,
                    legacy_request_hash=legacy_request_hash,
                    resource_id=content_id,
                )
                if existing:
                    session.rollback()
                    return LabelResultRead.model_validate(existing.response_body)
            content = get_content_or_404(session, content_id)
            try:
                event = apply_label(
                    session,
                    content,
                    payload.label,
                    user_id=user_id,
                    model_version=payload.model_version,
                    probability_at_label=payload.probability_at_label,
                )
            except LabelConflictError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                session.rollback()
                status_code = 404 if '不存在' in str(exc) else 409
                raise HTTPException(status_code=status_code, detail=str(exc)) from exc
            maybe_queue_training_snapshot(session)
            session.flush()
            model_version = active_model_version(session)
            labeled = get_content_or_404(session, content_id)
            is_watched = labeled.id in watched_content_ids(session, [labeled.id])
            result = LabelResultRead(
                **content_read(
                    labeled,
                    model_version,
                    is_watched=is_watched,
                    labeled_at=event.created_at,
                ).model_dump(),
                label_event_id=event.id,
            )
            if idempotency_key:
                save_idempotent_response(
                    session,
                    user_id,
                    idempotency_key,
                    request_hash,
                    200,
                    result.model_dump(mode='json'),
                )
            try:
                session.commit()
            except IntegrityError:
                session.rollback()
                if not idempotency_key:
                    raise
                existing = get_idempotent_response(
                    session,
                    user_id,
                    idempotency_key,
                    request_hash,
                    legacy_request_hash=legacy_request_hash,
                    resource_id=content_id,
                )
                if existing is None:
                    raise
                return LabelResultRead.model_validate(existing.response_body)
            break
        except HTTPException:
            session.rollback()
            raise
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)
    assert result is not None
    return result


@app.put('/api/v1/contents/{content_id}/watched', response_model=ContentRead)
def update_watched(
    content_id: str,
    payload: WatchedUpdate,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    is_watched = False
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        _begin_sqlite_write(session)
        try:
            content = get_content_or_404(session, content_id)
            is_watched = set_content_watched(session, content, payload.watched)
            session.commit()
            break
        except HTTPException:
            session.rollback()
            raise
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)
    refreshed = get_content_or_404(session, content_id)
    return content_read(
        refreshed,
        active_model_version(session),
        is_watched=is_watched,
        labeled_at=labeled_at_map(session, [refreshed]).get(refreshed.id),
    )


@app.post('/api/v1/contents/{content_id}/events', status_code=204)
def content_event(
    content_id: str,
    payload: EventCreate,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        _begin_sqlite_write(session)
        try:
            content = get_content_or_404(session, content_id)
            # Prefer PUT /watched for toggles; keep event path as one-way mark without clearing labels.
            if payload.event_type == 'watched':
                set_content_watched(session, content, True)
            else:
                session.add(ViewEvent(content_id=content_id, event_type=payload.event_type))
            session.commit()
            break
        except HTTPException:
            session.rollback()
            raise
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)
    return Response(status_code=204)


@app.get('/api/v1/xunlei/status', response_model=XunleiHealthRead)
def xunlei_status(
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    xunlei_client: XunleiClient | None = Depends(get_xunlei_client_optional),
):
    return get_xunlei_status(session, client=xunlei_client)


@app.post('/api/v1/xunlei/sync', response_model=XunleiSyncResult)
def xunlei_sync(
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
    xunlei_client: XunleiClient | None = Depends(get_xunlei_client_optional),
):
    return sync_xunlei_tasks(session, client=xunlei_client)


@app.post('/api/v1/contents/{content_id}/xunlei/preview', response_model=XunleiPreviewRead)
def xunlei_preview(
    content_id: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
    xunlei_client: XunleiClient | None = Depends(get_xunlei_client_optional),
):
    content = get_content_or_404(session, content_id)
    return preview_content_magnet(session, content, client=xunlei_client)


@app.post('/api/v1/contents/{content_id}/xunlei/download', response_model=XunleiDownloadResult)
def xunlei_download(
    content_id: str,
    payload: XunleiDownloadCreate | None = Body(default=None),
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
    idempotency_key: str | None = Header(default=None, alias='Idempotency-Key'),
    xunlei_client: XunleiClient | None = Depends(get_xunlei_client_optional),
):
    request_payload = payload or XunleiDownloadCreate()
    request_hash = request_body_hash({
        'method': 'POST',
        'path': f'/api/v1/contents/{content_id}/xunlei/download',
        'body': request_payload.model_dump(),
    })
    if idempotency_key:
        existing = get_idempotent_response(session, user.id, idempotency_key, request_hash)
        if existing:
            return XunleiDownloadResult.model_validate(existing.response_body)

    content = get_content_or_404(session, content_id)
    result = create_content_download(session, content, request_payload, client=xunlei_client)
    if idempotency_key:
        save_idempotent_response(
            session,
            user.id,
            idempotency_key,
            request_hash,
            200,
            result.model_dump(mode='json'),
        )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        if not idempotency_key:
            raise
        existing = get_idempotent_response(session, user.id, idempotency_key, request_hash)
        if existing is None:
            raise
        return XunleiDownloadResult.model_validate(existing.response_body)
    return result


@app.post('/api/v1/contents/{content_id}/xunlei/rename', response_model=XunleiRenameResult)
def xunlei_rename(
    content_id: str,
    payload: XunleiRenameRequest | None = Body(default=None),
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
    xunlei_client: XunleiClient | None = Depends(get_xunlei_client_optional),
):
    content = get_content_or_404(session, content_id)
    return rename_content_download(
        session,
        content,
        payload or XunleiRenameRequest(),
        client=xunlei_client,
    )


@app.get('/api/v1/labels/history', response_model=list[LabelEventRead])
def label_history(
    content_id: str | None = None,
    limit: int = 100,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    limit = min(max(limit, 1), 500)
    query = select(LabelEvent).order_by(LabelEvent.created_at.desc()).limit(limit)
    if content_id:
        query = query.where(LabelEvent.content_id == content_id)
    return list(session.scalars(query).all())


@app.post('/api/v1/labels/{event_id}/undo', response_model=ContentRead)
def undo_label_event(
    event_id: str,
    session: Session = Depends(get_session),
    user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    user_id = user.id
    restored_id: str | None = None
    for attempt in range(1, SQLITE_WRITE_MAX_ATTEMPTS + 1):
        _begin_sqlite_write(session)
        try:
            event = session.get(LabelEvent, event_id)
            if event is None:
                session.rollback()
                raise HTTPException(status_code=404, detail='标签事件不存在')
            try:
                content = undo_label(session, event, user_id=user_id)
            except LabelConflictError as exc:
                session.rollback()
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except ValueError as exc:
                session.rollback()
                status_code = 404 if '不存在' in str(exc) else 409
                raise HTTPException(status_code=status_code, detail=str(exc)) from exc
            restored_id = content.id
            session.commit()
            break
        except HTTPException:
            session.rollback()
            raise
        except OperationalError as exc:
            session.rollback()
            if not _is_sqlite_locked_error(exc) or attempt >= SQLITE_WRITE_MAX_ATTEMPTS:
                raise HTTPException(status_code=503, detail='数据库繁忙，请稍后重试') from exc
            time.sleep(SQLITE_WRITE_RETRY_BASE_SECONDS * attempt)
    assert restored_id is not None
    restored = get_content_or_404(session, restored_id)
    return content_read(
        restored,
        active_model_version(session),
        is_watched=restored.id in watched_content_ids(session, [restored.id]),
        labeled_at=labeled_at_map(session, [restored]).get(restored.id),
    )


@app.get('/api/v1/jobs', response_model=list[JobRead])
def list_jobs(limit: int = 50, session: Session = Depends(get_session), _user: User = Depends(require_user)):
    limit = min(max(limit, 1), 100)
    return session.scalars(select(Job).order_by(Job.created_at.desc()).limit(limit)).all()


@app.get('/api/v1/jobs/stats', response_model=JobStatsRead)
def job_stats(session: Session = Depends(get_session), _user: User = Depends(require_user)):
    def count_jobs(status: str) -> int:
        return int(session.scalar(
            select(func.count()).select_from(Job).where(Job.job_type == 'predict', Job.status == status)
        ) or 0)

    active = session.scalar(select(ModelVersion).where(ModelVersion.status == 'active'))
    scored_contents = (
        int(
            session.scalar(
                select(func.count(func.distinct(Prediction.content_id))).where(
                    Prediction.model_version == active.version
                )
            )
            or 0
        )
        if active is not None
        else 0
    )
    return JobStatsRead(
        contents_total=int(session.scalar(select(func.count()).select_from(ContentItem)) or 0),
        predictions_total=int(session.scalar(select(func.count()).select_from(Prediction)) or 0),
        scored_contents=scored_contents,
        predict_pending=count_jobs('pending'),
        predict_running=count_jobs('running'),
        predict_succeeded=count_jobs('succeeded'),
        predict_failed=count_jobs('failed'),
        active_model_version=active.version if active else None,
    )


@app.post('/api/v1/jobs/requeue', response_model=RequeueResult)
def requeue_jobs(
    payload: RequeueRequest | None = Body(default=None),
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    request_payload = payload or RequeueRequest()
    active = session.scalar(select(ModelVersion).where(ModelVersion.status == 'active'))
    if active is None:
        from .default_model import ensure_default_model

        active = ensure_default_model(session)
    if active is None:
        raise HTTPException(status_code=409, detail='当前没有可用的 active 模型')
    stats = requeue_predictions_for_model(
        session,
        active.version,
        only_missing=request_payload.only_missing,
        limit=request_payload.limit,
    )
    session.commit()
    return RequeueResult(**stats)


@app.get('/api/v1/models', response_model=list[ModelRead])
def list_models(session: Session = Depends(get_session), _user: User = Depends(require_user)):
    return session.scalars(select(ModelVersion).order_by(ModelVersion.created_at.desc())).all()


@app.post('/api/v1/models', response_model=ModelRead, status_code=201)
def register_model(
    payload: ModelRegister,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    checkpoint = Path(payload.checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise HTTPException(status_code=422, detail='模型文件不存在')
    if session.scalar(select(ModelVersion).where(ModelVersion.version == payload.version)):
        raise HTTPException(status_code=409, detail='模型版本已存在')
    metrics = dict(payload.metrics or {})
    if 'calibration_bias' not in metrics or metrics['calibration_bias'] is None:
        metrics['calibration_bias'] = float(payload.calibration_bias)
    model = ModelVersion(
        version=payload.version,
        checkpoint_path=str(checkpoint),
        decision_threshold=payload.decision_threshold,
        temperature=payload.temperature,
        metrics=metrics,
        data_manifest_hash=payload.data_manifest_hash,
    )
    session.add(model)
    session.commit()
    return model


@app.post('/api/v1/models/predict', response_model=OnlinePredictResult)
async def predict_online(
    files: list[UploadFile] = File(...),
    title: str = Form(default='', max_length=512),
    version: str | None = Form(default=None),
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    if not files or len(files) > ONLINE_PREDICT_MAX_FILES:
        raise HTTPException(status_code=422, detail=f'请上传 1 到 {ONLINE_PREDICT_MAX_FILES} 张图片')
    clean_version = version.strip() if version and version.strip() else None
    tmp_root = get_settings().platform_data_dir / 'tmp'
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmpdir:
        saved_paths: list[Path] = []
        total_bytes = 0
        for index, upload in enumerate(files):
            suffix = Path(upload.filename or '').suffix.lower()
            if suffix not in ONLINE_PREDICT_ALLOWED_EXTENSIONS:
                raise HTTPException(status_code=422, detail=f'不支持的图片格式: {suffix or "未知"}')
            destination = Path(tmpdir) / f'image_{index:02d}{suffix}'
            file_bytes = 0
            with destination.open('wb') as handle:
                while chunk := await upload.read(ONLINE_PREDICT_CHUNK_BYTES):
                    file_bytes += len(chunk)
                    total_bytes += len(chunk)
                    if file_bytes > ONLINE_PREDICT_MAX_FILE_BYTES or total_bytes > ONLINE_PREDICT_MAX_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail='上传图片体积超过限制（单张 10MB，总计 32MB）')
                    handle.write(chunk)
            if file_bytes == 0:
                raise HTTPException(status_code=422, detail='上传的图片文件不能为空')
            saved_paths.append(destination)
        try:
            return await anyio.to_thread.run_sync(
                _run_web_prediction,
                session,
                saved_paths,
                title,
                clean_version,
            )
        except HTTPException:
            raise
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get('/api/v1/models/{model_id}/download')
def download_model_bundle(
    model_id: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail='模型不存在')
    builder = getattr(candidates_module, 'build_model_bundle_zip', None)
    if not callable(builder):
        raise HTTPException(status_code=501, detail='模型打包功能尚未就绪')
    zip_path = builder(model)
    safe_version = _safe_filename_token(model.version)
    return FileResponse(zip_path, filename=f'{safe_version}_package.zip', media_type='application/zip')


@app.get('/api/v1/models/{model_id}/artifacts/{artifact_name}')
def download_model_artifact(
    model_id: str,
    artifact_name: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail='模型不存在')
    if '/' in artifact_name or '\\' in artifact_name or '..' in artifact_name:
        raise HTTPException(status_code=404, detail='不支持的模型产物文件')
    resolver = getattr(candidates_module, 'resolve_model_artifact', None)
    if not callable(resolver):
        raise HTTPException(status_code=501, detail='模型产物解析功能尚未就绪')
    artifact_path = resolver(model.checkpoint_path, artifact_name)
    suffix = artifact_path.suffix.lower()
    media_type = ARTIFACT_MEDIA_TYPES.get(suffix, 'application/octet-stream')
    if suffix == '.png':
        return FileResponse(artifact_path, media_type=media_type)
    safe_version = _safe_filename_token(model.version)
    return FileResponse(
        artifact_path,
        filename=f'{safe_version}_{artifact_name}',
        media_type=media_type,
    )


@app.post('/api/v1/models/{model_id}/activate', response_model=ModelRead)
def activate_model(
    model_id: str,
    force: bool = False,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail='模型不存在')
    if not Path(model.checkpoint_path).is_file():
        raise HTTPException(status_code=422, detail='模型文件已缺失')
    if (
        isinstance(model.metrics, dict)
        and model.metrics.get('format_version') is not None
        and int(model.metrics['format_version']) < 3
    ):
        raise HTTPException(status_code=422, detail='模型 checkpoint 版本低于 v3，请使用新版训练脚本重新训练')
    active = session.scalar(select(ModelVersion).where(ModelVersion.status == 'active'))
    if active and isinstance(model.metrics, dict) and isinstance(active.metrics, dict):
        cand = _metric_float(model.metrics, 'pr_auc')
        act = _metric_float(active.metrics, 'pr_auc')
        if cand is not None and act is not None and cand < act - 0.02 and not force:
            raise HTTPException(status_code=409, detail='候选 PR-AUC 低于 active 超过 0.02，请使用 force=true 覆盖')
    for row in session.scalars(select(ModelVersion).where(ModelVersion.status == 'active')).all():
        row.status = 'archived'
    model.status = 'active'
    model.activated_at = utcnow()
    queue_missing_predictions_for_model(session, model.version)
    session.commit()
    return model


@app.post('/api/v1/models/{model_id}/reject', response_model=ModelRead)
def reject_model(
    model_id: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail='模型不存在')
    if model.status == 'active':
        raise HTTPException(status_code=409, detail='不能直接拒绝 active 模型，请先回滚')
    model.status = 'rejected'
    session.commit()
    return model


@app.post('/api/v1/models/{model_id}/rollback', response_model=ModelRead)
def rollback_model(
    model_id: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    model = session.get(ModelVersion, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail='模型不存在')
    if not Path(model.checkpoint_path).is_file():
        raise HTTPException(status_code=422, detail='模型文件已缺失')
    if (
        isinstance(model.metrics, dict)
        and model.metrics.get('format_version') is not None
        and int(model.metrics['format_version']) < 3
    ):
        raise HTTPException(status_code=422, detail='模型 checkpoint 版本低于 v3，请使用新版训练脚本重新训练')
    for row in session.scalars(select(ModelVersion).where(ModelVersion.status == 'active')).all():
        row.status = 'archived'
    model.status = 'active'
    model.activated_at = utcnow()
    queue_missing_predictions_for_model(session, model.version)
    session.commit()
    return model


@app.get('/api/v1/training/status', response_model=TrainingStatusRead)
def training_status(session: Session = Depends(get_session), _user: User = Depends(require_user)):
    latest = session.scalar(select(TrainingSnapshot).order_by(TrainingSnapshot.created_at.desc()))
    label_query = select(LabelEvent).where(
        LabelEvent.source == 'explicit_web',
        ~exists(
            select(SnapshotLabelEvent.event_id)
            .where(SnapshotLabelEvent.event_id == LabelEvent.id)
        ),
    )
    count = len(session.scalars(label_query).all())
    threshold = get_settings().training_label_threshold
    return TrainingStatusRead(
        labels_since_last_snapshot=count,
        threshold=threshold,
        ready_for_snapshot=count >= threshold,
        latest_snapshot=latest,
    )


@app.get('/api/v1/training/snapshots', response_model=list[TrainingSnapshotRead])
def list_training_snapshots(session: Session = Depends(get_session), _user: User = Depends(require_user)):
    return session.scalars(select(TrainingSnapshot).order_by(TrainingSnapshot.created_at.desc())).all()


@app.post('/api/v1/training/snapshots', response_model=TrainingSnapshotRead, status_code=201)
def build_training_snapshot(
    payload: TrainingSnapshotCreate | None = Body(default=None),
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    include_external = bool(payload and payload.include_external)
    params = inspect.signature(create_snapshot).parameters
    if 'include_external' in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    ):
        return create_snapshot(session, include_external=include_external)
    return create_snapshot(session)


@app.get('/api/v1/training/snapshots/{snapshot_id}/download')
def download_training_snapshot(
    snapshot_id: str,
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
):
    snapshot = session.get(TrainingSnapshot, snapshot_id)
    if snapshot is None:
        raise HTTPException(status_code=404, detail='训练快照不存在')
    if snapshot.status != 'ready':
        raise HTTPException(status_code=409, detail='训练快照正在构建中')
    path = Path(snapshot.archive_path) if snapshot.archive_path else None
    if path is None or not path.is_file():
        raise HTTPException(status_code=410, detail='训练包文件已缺失')
    return FileResponse(path, filename=path.name, media_type='application/zip')


@app.post('/api/v1/training/candidates/import', response_model=ModelRead, status_code=201)
async def import_training_candidate(
    archive: UploadFile = File(...),
    version: str | None = Form(default=None),
    session: Session = Depends(get_session),
    _user: User = Depends(require_user),
    _: None = Depends(enforce_csrf),
):
    return await import_candidate(session, archive, version)


@app.get('/api/v1/training/candidates/{model_id}/comparison', response_model=CandidateComparison)
def compare_candidate(model_id: str, session: Session = Depends(get_session), _user: User = Depends(require_user)):
    candidate = session.get(ModelVersion, model_id)
    if candidate is None or candidate.status != 'candidate':
        raise HTTPException(status_code=404, detail='候选模型不存在')
    active = session.scalar(select(ModelVersion).where(ModelVersion.status == 'active'))
    warnings: list[str] = []
    hard_blocks: list[str] = []
    if not Path(candidate.checkpoint_path).is_file():
        hard_blocks.append('候选 checkpoint 文件缺失')
    cand_metrics = candidate.metrics if isinstance(candidate.metrics, dict) else {}
    act_metrics = active.metrics if active and isinstance(active.metrics, dict) else {}
    if cand_metrics.get('format_version') is not None and int(cand_metrics['format_version']) < 3:
        hard_blocks.append('候选模型 checkpoint 版本低于 v3，推理器不兼容')
    candidate_pr_auc = _metric_float(cand_metrics, 'pr_auc')
    active_pr_auc = _metric_float(act_metrics, 'pr_auc') if active else None
    if candidate_pr_auc is not None and active_pr_auc is not None and candidate_pr_auc < active_pr_auc - 0.02:
        warnings.append('候选模型的 PR-AUC 比当前模型低超过 0.02')
    cand_log_loss = _metric_float(cand_metrics, 'log_loss')
    act_log_loss = _metric_float(act_metrics, 'log_loss') if active else None
    if cand_log_loss is not None and act_log_loss is not None and cand_log_loss > act_log_loss + 0.05:
        warnings.append('候选模型的校准 LogLoss 高于当前模型超过 0.05')
    cand_ece = _metric_float(cand_metrics, 'ece')
    act_ece = _metric_float(act_metrics, 'ece') if active else None
    if cand_ece is not None and act_ece is not None and cand_ece > act_ece + 0.05:
        warnings.append('候选模型的校准误差 (ECE) 高于当前模型超过 0.05')
    if candidate.data_manifest_hash == '':
        warnings.append('候选包未提供数据 manifest 哈希')
    return CandidateComparison(candidate=candidate, active=active, warnings=warnings, hard_blocks=hard_blocks)


FRONTEND_DIST = Path(__file__).resolve().parents[1] / 'frontend' / 'dist'


def frontend_file(full_path: str) -> Path | None:
    root = FRONTEND_DIST.resolve()
    candidate = (root / full_path).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate if candidate.is_file() else None


if FRONTEND_DIST.is_dir():
    app.mount('/assets', StaticFiles(directory=FRONTEND_DIST / 'assets'), name='frontend-assets')

    @app.get('/')
    def spa_index():
        return FileResponse(FRONTEND_DIST / 'index.html')

    @app.get('/{full_path:path}')
    def spa_fallback(full_path: str, request: Request):
        if full_path.startswith('api/') or full_path.startswith('health'):
            raise HTTPException(status_code=404, detail='Not Found')
        candidate = frontend_file(full_path)
        if candidate is None and '..' in Path(full_path).parts:
            raise HTTPException(status_code=404, detail='Not Found')
        if candidate is not None:
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / 'index.html')
