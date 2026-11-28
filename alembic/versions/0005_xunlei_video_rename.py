"""Add leaf video rename columns to xunlei_downloads

Revision ID: 0005_xunlei_video_rename
Revises: 0004_xunlei_downloads
Create Date: 2026-11-28 12:00:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = '0005_xunlei_video_rename'
down_revision = '0004_xunlei_downloads'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if 'xunlei_downloads' not in set(inspector.get_table_names()):
        return

    existing_cols = {col['name'] for col in inspector.get_columns('xunlei_downloads')}
    if 'task_file_id' not in existing_cols:
        op.add_column(
            'xunlei_downloads',
            sa.Column('task_file_id', sa.String(length=128), nullable=False, server_default=''),
        )
    if 'rename_videos' not in existing_cols:
        op.add_column(
            'xunlei_downloads',
            sa.Column('rename_videos', sa.Boolean(), nullable=False, server_default=sa.text('1')),
        )
    if 'rename_status' not in existing_cols:
        op.add_column(
            'xunlei_downloads',
            sa.Column('rename_status', sa.String(length=24), nullable=False, server_default='waiting'),
        )
    if 'renamed_files' not in existing_cols:
        op.add_column(
            'xunlei_downloads',
            sa.Column('renamed_files', sa.JSON(), nullable=False, server_default='[]'),
        )
    if 'rename_error' not in existing_cols:
        op.add_column(
            'xunlei_downloads',
            sa.Column('rename_error', sa.Text(), nullable=False, server_default=''),
        )

    existing_indexes = {idx['name'] for idx in sa.inspect(bind).get_indexes('xunlei_downloads')}
    if 'ix_xunlei_downloads_rename_status' not in existing_indexes:
        op.create_index('ix_xunlei_downloads_rename_status', 'xunlei_downloads', ['rename_status'], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if 'xunlei_downloads' not in set(inspector.get_table_names()):
        return

    existing_indexes = {idx['name'] for idx in inspector.get_indexes('xunlei_downloads')}
    if 'ix_xunlei_downloads_rename_status' in existing_indexes:
        op.drop_index('ix_xunlei_downloads_rename_status', table_name='xunlei_downloads')

    existing_cols = {col['name'] for col in sa.inspect(bind).get_columns('xunlei_downloads')}
    with op.batch_alter_table('xunlei_downloads') as batch_op:
        for col_name in ('rename_error', 'renamed_files', 'rename_status', 'rename_videos', 'task_file_id'):
            if col_name in existing_cols:
                batch_op.drop_column(col_name)
