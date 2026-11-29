import logging
import sqlite3
import threading
from datetime import timedelta, timezone

from sqlalchemy import event, select

from platform_app.auth import COOKIE_NAME, CSRF_COOKIE_NAME
from platform_app.database import SessionLocal, get_engine
from platform_app.main import _run_startup_migrations, app
from platform_app.models import (
    AuthSession,
    ContentItem,
    Job,
    MediaAsset,
    ModelVersion,
    WorkerHeartbeat,
    utcnow,
)
from platform_app.worker import PredictionWorker
from tests.conftest import make_image


class _FakePredictor:
    def __init__(self, _path):
        self.decision_threshold = 0.5
        self.temperature = 1.0

    def predict_from_paths(self, _paths, _title):
        return {
            'probability': 0.88,
            'prediction': 1,
            'decision_threshold': self.decision_threshold,
        }


def _ingest_one(auth_client, media_root, slug: str) -> tuple[str, str]:
    image = make_image(media_root / f'{slug}.jpg')
    resp = auth_client.post(
        '/api/v1/ingest/content',
        headers={'X-Ingest-Key': 'test-ingest-key'},
        json={
            'content_key': f'url:{slug}',
            'source_url': f'https://example.com/{slug}',
            'title_clean': f'title {slug}',
            'media': [{'source_path': str(image), 'ordinal': 1}],
        },
    )
    assert resp.status_code == 201, resp.text
    body = resp.json()
    return body['content_id'], body['content']['media'][0]['id']


def test_session_reissues_missing_csrf_cookie_with_lax_samesite(client, platform_env):
    setup = client.post(
        '/api/v1/auth/setup',
        json={
            'username': 'owner',
            'password': 'change-this-to-a-long-password',
        },
    )
    assert setup.status_code == 201
    set_cookies = [value.lower() for value in setup.headers.get_list('set-cookie')]
    assert any(COOKIE_NAME.lower() in header and 'samesite=lax' in header for header in set_cookies)
    assert any(CSRF_COOKIE_NAME.lower() in header and 'samesite=lax' in header for header in set_cookies)

    initial_csrf = client.cookies.get(CSRF_COOKIE_NAME)
    assert initial_csrf
    client.headers.update({'X-CSRF-Token': initial_csrf})
    content_id, _ = _ingest_one(client, platform_env['media_root'], 'csrf-self-heal')

    # Simulate mobile Safari/WebKit ITP evicting non-HttpOnly CSRF cookie while HttpOnly session survives.
    client.cookies.delete(CSRF_COOKIE_NAME)
    blocked = client.post(f'/api/v1/contents/{content_id}/label', json={'label': 1})
    assert blocked.status_code == 403

    # GET /api/v1/auth/session must re-seed preference_platform_csrf so subsequent writes succeed.
    session_resp = client.get('/api/v1/auth/session')
    assert session_resp.status_code == 200
    assert session_resp.json()['username'] == 'owner'
    session_set_cookies = [value.lower() for value in session_resp.headers.get_list('set-cookie')]
    assert any(CSRF_COOKIE_NAME.lower() in header and 'samesite=lax' in header for header in session_set_cookies)

    reissued_csrf = client.cookies.get(CSRF_COOKIE_NAME)
    assert reissued_csrf
    client.headers.update({'X-CSRF-Token': reissued_csrf})

    labeled = client.post(f'/api/v1/contents/{content_id}/label', json={'label': 1})
    assert labeled.status_code == 200, labeled.text
    assert labeled.json()['current_label'] == 1


def test_logout_tolerates_evicted_csrf_cookie_but_rejects_mismatch_when_present(auth_client):
    # When CSRF cookie is present, a mismatched X-CSRF-Token must still fail with 403.
    mismatch = auth_client.post(
        '/api/v1/auth/logout',
        headers={'X-CSRF-Token': 'wrong-csrf-token'},
    )
    assert mismatch.status_code == 403
    assert auth_client.get('/api/v1/auth/session').status_code == 200

    # When CSRF cookie was evicted by the browser, logout must succeed and clear the session.
    auth_client.cookies.delete(CSRF_COOKIE_NAME)
    auth_client.headers.pop('X-CSRF-Token', None)
    logged_out = auth_client.post('/api/v1/auth/logout')
    assert logged_out.status_code == 204

    with SessionLocal() as session:
        assert session.scalars(select(AuthSession)).all() == []

    after = auth_client.get('/api/v1/auth/session')
    assert after.status_code == 401


def test_label_and_undo_preserve_is_watched_flag(auth_client, platform_env):
    content_id, _ = _ingest_one(auth_client, platform_env['media_root'], 'watched-label')

    watched_resp = auth_client.put(f'/api/v1/contents/{content_id}/watched', json={'watched': True})
    assert watched_resp.status_code == 200
    assert watched_resp.json()['is_watched'] is True

    labeled = auth_client.post(
        f'/api/v1/contents/{content_id}/label',
        json={'label': 1},
        headers={'Idempotency-Key': 'watched-label-idem-1'},
    )
    assert labeled.status_code == 200, labeled.text
    labeled_body = labeled.json()
    assert labeled_body['current_label'] == 1
    assert labeled_body['is_watched'] is True

    # Idempotent replay also preserves is_watched=True.
    replayed = auth_client.post(
        f'/api/v1/contents/{content_id}/label',
        json={'label': 1},
        headers={'Idempotency-Key': 'watched-label-idem-1'},
    )
    assert replayed.status_code == 200
    assert replayed.json()['is_watched'] is True

    # Watched items stay archived in watched filter rather than leaking back into active like list.
    liked_list = auth_client.get('/api/v1/contents', params={'label': 1})
    watched_list = auth_client.get('/api/v1/contents', params={'watched': 'true'})
    assert all(item['id'] != content_id for item in liked_list.json()['items'])
    assert any(item['id'] == content_id for item in watched_list.json()['items'])

    undone = auth_client.post(f"/api/v1/labels/{labeled_body['label_event_id']}/undo")
    assert undone.status_code == 200, undone.text
    undone_body = undone.json()
    assert undone_body['current_label'] is None
    assert undone_body['is_watched'] is True


def test_sqlite_wal_snapshot_upgrade_and_transient_lock_retry(auth_client, platform_env):
    content_id, media_id = _ingest_one(auth_client, platform_env['media_root'], 'wal-contention')

    # Part 1: Reproduce exact SQLITE_BUSY_SNAPSHOT sequence —
    # require_user opens a DEFERRED read snapshot on the request session, then a concurrent
    # worker commits a WAL frame before label_content / undo / watched / events begins writing.
    from fastapi import Cookie, Depends
    from platform_app.auth import require_user as real_require_user
    from platform_app.database import get_session

    wal_bumps = {'count': 0}

    def override_require_user(
        session_token: str | None = Cookie(default=None, alias=COOKIE_NAME),
        session=Depends(get_session),
    ):
        resolved_user = real_require_user(session_token=session_token, session=session)
        with SessionLocal() as writer_session:
            hb = writer_session.scalar(select(WorkerHeartbeat).where(WorkerHeartbeat.worker_id == 'bg-worker'))
            if hb is None:
                writer_session.add(WorkerHeartbeat(worker_id='bg-worker', model_version='v1', last_seen_at=utcnow()))
            else:
                hb.last_seen_at = utcnow()
            writer_session.commit()
            wal_bumps['count'] += 1
        return resolved_user

    app.dependency_overrides[real_require_user] = override_require_user
    try:
        labeled = auth_client.post(f'/api/v1/contents/{content_id}/label', json={'label': 1})
        assert labeled.status_code == 200, labeled.text
        event_id = labeled.json()['label_event_id']

        undone = auth_client.post(f'/api/v1/labels/{event_id}/undo')
        assert undone.status_code == 200, undone.text

        watched = auth_client.put(f'/api/v1/contents/{content_id}/watched', json={'watched': True})
        assert watched.status_code == 200, watched.text

        ev = auth_client.post(f'/api/v1/contents/{content_id}/events', json={'event_type': 'skip'})
        assert ev.status_code == 204, ev.text
        assert wal_bumps['count'] == 4
    finally:
        app.dependency_overrides.pop(real_require_user, None)

    # Part 2: Real SQLite BEGIN IMMEDIATE lock contention where attempt 1 hits OperationalError
    # ('database is locked') and retry succeeds once the competing writer commits.
    engine = get_engine()
    lock_acquired = threading.Event()
    release_lock = threading.Event()
    observed_lock_errors = {'count': 0}

    def set_short_busy_timeout(dbapi_conn, _conn_rec, _conn_proxy):
        cursor = dbapi_conn.cursor()
        cursor.execute('PRAGMA busy_timeout=10')
        cursor.close()

    def on_handle_error(exception_context):
        if 'locked' in str(exception_context.original_exception).lower():
            observed_lock_errors['count'] += 1
            release_lock.set()

    def hold_write_lock(wait_event: threading.Event):
        raw_conn = sqlite3.connect(str(platform_env['db_path']), timeout=0.01, isolation_level=None)
        try:
            raw_conn.execute('BEGIN IMMEDIATE')
            raw_conn.execute(
                "UPDATE worker_heartbeats SET model_version = 'locked' WHERE worker_id = 'bg-worker'"
            )
            lock_acquired.set()
            wait_event.wait(timeout=5.0)
            raw_conn.execute('COMMIT')
        finally:
            raw_conn.close()

    event.listen(engine, 'checkout', set_short_busy_timeout)
    event.listen(engine, 'handle_error', on_handle_error)
    try:
        holder = threading.Thread(target=hold_write_lock, args=(release_lock,))
        holder.start()
        assert lock_acquired.wait(timeout=2.0)

        retried = auth_client.post(f'/api/v1/contents/{content_id}/label', json={'label': 0})
        holder.join(timeout=5.0)
        assert retried.status_code == 200, retried.text
        assert retried.json()['current_label'] == 0
        assert retried.json()['is_watched'] is True
        assert observed_lock_errors['count'] >= 1

        # Part 3: When a writer holds the lock across all retries, return 503 (never 500)
        # and ensure missing-media GET still returns 410 instead of 500.
        lock_acquired.clear()
        hold_forever = threading.Event()
        event.remove(engine, 'handle_error', on_handle_error)
        blocker = threading.Thread(target=hold_write_lock, args=(hold_forever,))
        blocker.start()
        assert lock_acquired.wait(timeout=2.0)
        try:
            busy_resp = auth_client.post(f'/api/v1/contents/{content_id}/label', json={'label': 1})
            assert busy_resp.status_code == 503
            assert '数据库繁忙' in busy_resp.json()['detail']

            (platform_env['media_root'] / 'wal-contention.jpg').unlink()
            missing_media = auth_client.get(f'/api/v1/contents/{content_id}/media/{media_id}')
            assert missing_media.status_code == 410
        finally:
            hold_forever.set()
            blocker.join(timeout=5.0)
    finally:
        if event.contains(engine, 'handle_error', on_handle_error):
            event.remove(engine, 'handle_error', on_handle_error)
        event.remove(engine, 'checkout', set_short_busy_timeout)
        engine.dispose()


def test_startup_migrations_do_not_disable_uvicorn_loggers(platform_env):
    logger_names = ('uvicorn', 'uvicorn.error', 'uvicorn.access')
    for name in logger_names:
        logger = logging.getLogger(name)
        logger.disabled = False

    _run_startup_migrations()

    for name in logger_names:
        assert logging.getLogger(name).disabled is False, f'{name} logger was disabled by Alembic fileConfig'


def test_worker_idle_heartbeat_preserves_model_version_and_batches_item_commit(platform_env):
    ckpt = platform_env['data_dir'] / 'worker-model.pth'
    ckpt.write_bytes(b'fake-weights')

    with SessionLocal() as session:
        model = ModelVersion(
            version='v-prod-keep',
            status='active',
            checkpoint_path=str(ckpt),
            metrics={'pr_auc': 0.75},
        )
        session.add(model)
        content_ids = []
        for idx in range(2):
            img = make_image(platform_env['media_root'] / f'worker_hb_{idx}.jpg')
            content = ContentItem(
                content_key=f'url:worker-hb-{idx}',
                content_group_id=f'g-hb-{idx}',
                title_clean=f'worker hb {idx}',
            )
            session.add(content)
            session.flush()
            session.add(MediaAsset(content_id=content.id, source_path=str(img), ordinal=1, file_size=10))
            session.add(Job(job_type='predict', payload={'content_id': content.id}))
            content_ids.append(content.id)
        session.commit()

    worker = PredictionWorker(worker_id='hb-worker', batch_size=8, predictor_factory=_FakePredictor)

    # Verify process_predict_jobs commits once per item (prediction + job + heartbeat together) instead of twice.
    engine = get_engine()
    commits = {'count': 0}

    def count_commit(_conn):
        commits['count'] += 1

    with SessionLocal() as session:
        claimed = worker._claim_batch(session, 'predict')
        assert len(claimed) == 2
        event.listen(engine, 'commit', count_commit)
        try:
            worker.process_predict_jobs(session, claimed)
        finally:
            event.remove(engine, 'commit', count_commit)
    assert commits['count'] == 2

    with SessionLocal() as session:
        hb = session.scalar(select(WorkerHeartbeat).where(WorkerHeartbeat.worker_id == 'hb-worker'))
        assert hb is not None
        assert hb.model_version == 'v-prod-keep'
        previous_seen = utcnow() - timedelta(seconds=30)
        hb.last_seen_at = previous_seen
        session.commit()

    # Idle run_once on warm worker preserves model_version.
    assert worker.run_once() is False
    with SessionLocal() as session:
        hb = session.scalar(select(WorkerHeartbeat).where(WorkerHeartbeat.worker_id == 'hb-worker'))
        assert hb.model_version == 'v-prod-keep'
        seen_warm = hb.last_seen_at.replace(tzinfo=timezone.utc) if hb.last_seen_at.tzinfo is None else hb.last_seen_at
        assert seen_warm > previous_seen
        previous_seen_cold = utcnow() - timedelta(seconds=30)
        hb.last_seen_at = previous_seen_cold
        session.commit()

    # Idle run_once on cold-started worker (manager.model_version is None) also preserves DB row's model_version.
    cold_worker = PredictionWorker(worker_id='hb-worker', batch_size=8, predictor_factory=_FakePredictor)
    assert cold_worker.manager.model_version is None
    assert cold_worker.run_once() is False
    with SessionLocal() as session:
        hb = session.scalar(select(WorkerHeartbeat).where(WorkerHeartbeat.worker_id == 'hb-worker'))
        assert hb.model_version == 'v-prod-keep'
        seen_cold = hb.last_seen_at.replace(tzinfo=timezone.utc) if hb.last_seen_at.tzinfo is None else hb.last_seen_at
        assert seen_cold > previous_seen_cold
