from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text

from platform_app.config import clear_settings_cache
from platform_app.database import Base


def test_alembic_upgrade_creates_snapshot_event_membership(tmp_path, monkeypatch):
    database = tmp_path / 'migrated.db'
    monkeypatch.setenv('DATABASE_URL', f'sqlite:///{database.as_posix()}')
    clear_settings_cache()
    try:
        command.upgrade(Config('alembic.ini'), 'head')
        engine = create_engine(f'sqlite:///{database.as_posix()}')
        try:
            schema = inspect(engine)
            assert 'snapshot_label_events' in schema.get_table_names()
            assert 'xunlei_downloads' in schema.get_table_names()
            columns = {column['name'] for column in schema.get_columns('snapshot_label_events')}
            assert columns == {'event_id', 'snapshot_id'}
            content_columns = {column['name'] for column in schema.get_columns('content_items')}
            assert 'label_version' in content_columns
            xunlei_columns = {column['name'] for column in schema.get_columns('xunlei_downloads')}
            assert {
                'id',
                'content_id',
                'info_hash',
                'xunlei_task_id',
                'phase',
                'selected_files',
                'task_file_id',
                'rename_videos',
                'rename_status',
                'renamed_files',
                'rename_error',
            } <= xunlei_columns
            with engine.connect() as connection:
                version = connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one()
            assert version == '0005_xunlei_video_rename'
        finally:
            engine.dispose()
    finally:
        clear_settings_cache()


def test_alembic_bootstraps_an_unstamped_create_all_database(tmp_path, monkeypatch):
    database = tmp_path / 'legacy-create-all.db'
    url = f'sqlite:///{database.as_posix()}'
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('DROP TABLE snapshot_label_events'))
        connection.execute(text('ALTER TABLE content_items DROP COLUMN label_version'))
    engine.dispose()

    monkeypatch.setenv('DATABASE_URL', url)
    clear_settings_cache()
    try:
        command.upgrade(Config('alembic.ini'), 'head')
        migrated = create_engine(url)
        try:
            schema = inspect(migrated)
            assert 'snapshot_label_events' in schema.get_table_names()
            assert 'xunlei_downloads' in schema.get_table_names()
            with migrated.connect() as connection:
                version = connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one()
            assert version == '0005_xunlei_video_rename'
            content_columns = {column['name'] for column in schema.get_columns('content_items')}
            assert 'label_version' in content_columns
        finally:
            migrated.dispose()
    finally:
        clear_settings_cache()


def test_alembic_bootstraps_create_all_db_missing_only_label_version(tmp_path, monkeypatch):
    database = tmp_path / 'missing-label-version.db'
    url = f'sqlite:///{database.as_posix()}'
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('ALTER TABLE content_items DROP COLUMN label_version'))
    engine.dispose()

    monkeypatch.setenv('DATABASE_URL', url)
    clear_settings_cache()
    try:
        command.upgrade(Config('alembic.ini'), 'head')
        migrated = create_engine(url)
        try:
            schema = inspect(migrated)
            assert 'xunlei_downloads' in schema.get_table_names()
            content_columns = {column['name'] for column in schema.get_columns('content_items')}
            assert 'label_version' in content_columns
            with migrated.connect() as connection:
                version = connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one()
            assert version == '0005_xunlei_video_rename'
        finally:
            migrated.dispose()
    finally:
        clear_settings_cache()


def test_alembic_bootstraps_legacy_0003_db_and_runs_0004(tmp_path, monkeypatch):
    database = tmp_path / 'legacy-0003.db'
    url = f'sqlite:///{database.as_posix()}'
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('DROP TABLE xunlei_downloads'))
    engine.dispose()

    monkeypatch.setenv('DATABASE_URL', url)
    clear_settings_cache()
    try:
        command.upgrade(Config('alembic.ini'), 'head')
        migrated = create_engine(url)
        try:
            schema = inspect(migrated)
            assert 'xunlei_downloads' in schema.get_table_names()
            xunlei_columns = {column['name'] for column in schema.get_columns('xunlei_downloads')}
            assert {'task_file_id', 'rename_videos', 'rename_status', 'renamed_files', 'rename_error'} <= xunlei_columns
            with migrated.connect() as connection:
                version = connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one()
            assert version == '0005_xunlei_video_rename'
        finally:
            migrated.dispose()
    finally:
        clear_settings_cache()


def test_alembic_bootstraps_legacy_0004_db_and_runs_0005(tmp_path, monkeypatch):
    database = tmp_path / 'legacy-0004.db'
    url = f'sqlite:///{database.as_posix()}'
    engine = create_engine(url)
    Base.metadata.create_all(engine)
    with engine.begin() as connection:
        connection.execute(text('DROP INDEX IF EXISTS ix_xunlei_downloads_rename_status'))
        for col in ('task_file_id', 'rename_videos', 'rename_status', 'renamed_files', 'rename_error'):
            connection.execute(text(f'ALTER TABLE xunlei_downloads DROP COLUMN {col}'))
    engine.dispose()

    monkeypatch.setenv('DATABASE_URL', url)
    clear_settings_cache()
    try:
        command.upgrade(Config('alembic.ini'), 'head')
        migrated = create_engine(url)
        try:
            schema = inspect(migrated)
            xunlei_columns = {column['name'] for column in schema.get_columns('xunlei_downloads')}
            assert {'task_file_id', 'rename_videos', 'rename_status', 'renamed_files', 'rename_error'} <= xunlei_columns
            index_names = {idx['name'] for idx in schema.get_indexes('xunlei_downloads')}
            assert 'ix_xunlei_downloads_rename_status' in index_names
            with migrated.connect() as connection:
                version = connection.execute(text('SELECT version_num FROM alembic_version')).scalar_one()
            assert version == '0005_xunlei_video_rename'
        finally:
            migrated.dispose()
    finally:
        clear_settings_cache()
