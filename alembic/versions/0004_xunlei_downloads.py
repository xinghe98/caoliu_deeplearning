"""Add xunlei_downloads table

Revision ID: 0004_xunlei_downloads
Revises: 0003_content_label_version
Create Date: 2026-11-28 00:00:00.000000
"""

from alembic import op
import sqlalchemy as sa


revision = '0004_xunlei_downloads'
down_revision = '0003_content_label_version'
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    existing_tables = set(inspector.get_table_names())
    if 'xunlei_downloads' not in existing_tables:
        op.create_table(
            'xunlei_downloads',
            sa.Column('id', sa.String(length=36), nullable=False),
            sa.Column('content_id', sa.String(length=36), nullable=False),
            sa.Column('info_hash', sa.String(length=40), nullable=False),
            sa.Column('xunlei_task_id', sa.String(length=128), nullable=False),
            sa.Column('space', sa.String(length=128), nullable=False),
            sa.Column('archive_name', sa.Text(), nullable=False),
            sa.Column('parent_folder_id', sa.String(length=128), nullable=False),
            sa.Column('target_path', sa.Text(), nullable=False),
            sa.Column('sub_file_index', sa.Text(), nullable=False),
            sa.Column('selected_files', sa.JSON(), nullable=False),
            sa.Column('total_bytes', sa.BigInteger(), nullable=False),
            sa.Column('phase', sa.String(length=32), nullable=False),
            sa.Column('progress', sa.Integer(), nullable=False),
            sa.Column('speed_bytes', sa.BigInteger(), nullable=False),
            sa.Column('error_message', sa.Text(), nullable=False),
            sa.Column('created_at', sa.DateTime(timezone=True), nullable=False),
            sa.Column('updated_at', sa.DateTime(timezone=True), nullable=False),
            sa.Column('synced_at', sa.DateTime(timezone=True), nullable=True),
            sa.ForeignKeyConstraint(['content_id'], ['content_items.id'], ondelete='CASCADE'),
            sa.PrimaryKeyConstraint('id'),
        )

    existing_indexes = {idx['name'] for idx in sa.inspect(bind).get_indexes('xunlei_downloads')}
    if 'ix_xunlei_downloads_content_id' not in existing_indexes:
        op.create_index('ix_xunlei_downloads_content_id', 'xunlei_downloads', ['content_id'], unique=True)
    if 'ix_xunlei_downloads_info_hash' not in existing_indexes:
        op.create_index('ix_xunlei_downloads_info_hash', 'xunlei_downloads', ['info_hash'], unique=False)
    if 'ix_xunlei_downloads_xunlei_task_id' not in existing_indexes:
        op.create_index('ix_xunlei_downloads_xunlei_task_id', 'xunlei_downloads', ['xunlei_task_id'], unique=False)
    if 'ix_xunlei_downloads_phase' not in existing_indexes:
        op.create_index('ix_xunlei_downloads_phase', 'xunlei_downloads', ['phase'], unique=False)


def downgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if 'xunlei_downloads' in set(inspector.get_table_names()):
        op.drop_table('xunlei_downloads')
