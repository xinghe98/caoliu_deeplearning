"""Register and activate DEFAULT_MODEL_PATH when no active model exists."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from .candidates import _first_float, _normalize_noise_filter, _sanitize_json_value
from .config import get_settings
from .models import ModelVersion, utcnow


def _checkpoint_meta(path: Path) -> tuple[float, float, dict, str]:
    threshold = 0.5
    temperature = 1.0
    metrics: dict = {'source': 'default-env'}
    data_hash = ''
    try:
        import torch

        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if isinstance(checkpoint, dict):
            threshold = _first_float(checkpoint.get('decision_threshold'), default=threshold)
            temperature = _first_float(checkpoint.get('temperature'), default=temperature)
            data_hash = str(checkpoint.get('data_manifest_hash', '') or '')
            report = checkpoint.get('metrics')
            if isinstance(report, dict):
                sanitized_report = _sanitize_json_value(report)
                if isinstance(sanitized_report, dict):
                    metrics = {**sanitized_report, 'source': 'default-env'}
            elif 'val_acc' in checkpoint:
                metrics = {
                    'source': 'default-env',
                    'val_acc': _first_float(checkpoint.get('val_acc'), default=0.0),
                }
            if 'calibration_bias' in checkpoint and checkpoint['calibration_bias'] is not None and 'calibration_bias' not in metrics:
                metrics['calibration_bias'] = _first_float(checkpoint.get('calibration_bias'), default=0.0)

            raw_format_version = checkpoint.get('format_version')
            if raw_format_version is None and 'model_config' in checkpoint:
                raw_format_version = 1
            if raw_format_version is not None:
                sanitized_fmt = _sanitize_json_value(raw_format_version)
                if sanitized_fmt is not None:
                    metrics['format_version'] = int(sanitized_fmt)

            noise_summary = checkpoint.get('noise_filter_summary')
            if isinstance(noise_summary, dict):
                metrics['noise_filter'] = _normalize_noise_filter(noise_summary)

            sanitized_metrics = _sanitize_json_value(metrics)
            if isinstance(sanitized_metrics, dict):
                metrics = sanitized_metrics
    except Exception:
        pass
    return threshold, temperature, metrics, data_hash


def ensure_default_model(session: Session) -> ModelVersion | None:
    """If nothing is active, register/activate the env default checkpoint.

    Manual upload + activate always wins: as long as any row is ``active``,
    this function is a no-op.
    """
    active = session.scalar(select(ModelVersion).where(ModelVersion.status == 'active'))
    if active is not None:
        return active

    settings = get_settings()
    path = settings.resolved_default_model_path
    if path is None or not path.is_file():
        return None

    version = (settings.default_model_version or 'default-env').strip() or 'default-env'
    model = session.scalar(select(ModelVersion).where(ModelVersion.version == version))
    if model is None:
        threshold, temperature, metrics, data_hash = _checkpoint_meta(path)
        model = ModelVersion(
            version=version,
            status='active',
            checkpoint_path=str(path),
            decision_threshold=threshold,
            temperature=temperature,
            metrics=metrics,
            data_manifest_hash=data_hash,
            activated_at=utcnow(),
        )
        session.add(model)
    else:
        model.checkpoint_path = str(path)
        model.status = 'active'
        model.activated_at = utcnow()
        if not model.metrics:
            model.metrics = {'source': 'default-env'}
    session.commit()
    session.refresh(model)
    return model
