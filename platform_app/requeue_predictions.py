"""Enqueue predict jobs for contents missing a score under the active model."""

from __future__ import annotations

import argparse

from sqlalchemy import select

from platform_app.config import clear_settings_cache
from platform_app.database import SessionLocal, configure_engine
from platform_app.default_model import ensure_default_model
from platform_app.models import ModelVersion
from platform_app.services import requeue_predictions_for_model


def requeue(*, only_missing: bool = True, limit: int | None = None) -> dict[str, int | str]:
    clear_settings_cache()
    configure_engine()
    with SessionLocal() as session:
        active = ensure_default_model(session) or session.scalar(
            select(ModelVersion).where(ModelVersion.status == 'active')
        )
        if active is None:
            raise SystemExit('没有 active 模型，请配置 DEFAULT_MODEL_PATH 或先发布模型')

        stats = requeue_predictions_for_model(
            session,
            active.version,
            only_missing=only_missing,
            limit=limit,
        )
        session.commit()
        return {
            'queued': int(stats['queued']),
            'skipped': int(stats['skipped']),
            'pending_jobs': int(stats['pending_jobs']),
            'model': str(stats['model_version']),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='为缺少预测分的内容补建 predict 任务')
    parser.add_argument('--all', action='store_true', help='忽略已有分数，全部重排队')
    parser.add_argument('--limit', type=int, default=None, help='最多新建多少任务')
    args = parser.parse_args(argv)
    stats = requeue(only_missing=not args.all, limit=args.limit)
    print(
        f"model={stats['model']} queued={stats['queued']} "
        f"skipped={stats['skipped']} pending_jobs={stats['pending_jobs']}"
    )
    print('请确保 worker 在运行: python -m platform_app.worker')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
