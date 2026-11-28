"""Safe import, validation, and export for model packages returned by a GPU server."""

import hashlib
import json
import math
import os
import pickle
import shutil
import stat
import uuid
import zipfile
from pathlib import Path

import numpy as np
import torch
from fastapi import HTTPException, UploadFile
from sqlalchemy.orm import Session

from .config import get_settings
from .models import ModelVersion


ALLOWED_MODEL_ARTIFACTS: tuple[str, ...] = (
    'best_model.pth',
    'evaluation_report.json',
    'model_manifest.json',
    'training_history.json',
    'training_history.png',
    'validation_predictions.csv',
    'validation_error_cases.csv',
    'external_test_predictions.csv',
    'external_test_error_cases.csv',
    'split_manifest.csv',
    'suspected_label_errors.csv',
    'dynamic_high_loss_samples.csv',
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _sanitize_json_value(value):
    """Recursively convert numpy scalars/containers to JSON-safe Python primitives."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            return None
        return numeric
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_sanitize_json_value(item) for item in value.tolist()]
    if hasattr(value, 'item') and callable(value.item):
        try:
            return _sanitize_json_value(value.item())
        except Exception:
            pass
    return str(value)


def _normalize_noise_filter(raw: dict) -> dict:
    """Sanitize OOF label-noise summary while keeping v3 train.py and Web UI keys aligned."""
    cleaned = _sanitize_json_value(raw)
    if not isinstance(cleaned, dict):
        return {}
    if 'applied' in cleaned and 'enabled' not in cleaned:
        cleaned['enabled'] = bool(cleaned['applied'])
    elif 'enabled' in cleaned and 'applied' not in cleaned:
        cleaned['applied'] = bool(cleaned['enabled'])

    if 'excluded' in cleaned and 'removed_count' not in cleaned and cleaned['excluded'] is not None:
        cleaned['removed_count'] = int(cleaned['excluded'])
    elif 'removed_count' in cleaned and 'excluded' not in cleaned and cleaned['removed_count'] is not None:
        cleaned['excluded'] = int(cleaned['removed_count'])

    if 'total' in cleaned and 'total_train_samples' not in cleaned and cleaned['total'] is not None:
        cleaned['total_train_samples'] = int(cleaned['total'])
    elif 'total_train_samples' in cleaned and 'total' not in cleaned and cleaned['total_train_samples'] is not None:
        cleaned['total'] = int(cleaned['total_train_samples'])

    if 'suspected_count' not in cleaned and ('excluded' in cleaned or 'downweighted' in cleaned):
        excluded = int(cleaned.get('excluded') or 0)
        downweighted = int(cleaned.get('downweighted') or 0)
        cleaned['suspected_count'] = excluded + downweighted

    total_samples = cleaned.get('total_train_samples')
    suspected_count = cleaned.get('suspected_count')
    if (
        'suspected_rate' not in cleaned
        and isinstance(total_samples, int)
        and total_samples > 0
        and isinstance(suspected_count, int)
    ):
        cleaned['suspected_rate'] = round(suspected_count / total_samples, 4)
    return cleaned


def _first_float(*values, default: float) -> float:
    for value in values:
        if value is None:
            continue
        sanitized = _sanitize_json_value(value)
        if sanitized is not None:
            return float(sanitized)
    return float(default)


def _is_weights_only_globals_error(exc: BaseException) -> bool:
    message = str(exc)
    markers = (
        'Weights only load failed',
        'Unsupported global',
        'allowed global',
        'is forbidden',
        'safe_globals',
    )
    return any(marker in message for marker in markers)


def _load_checkpoint_safely(checkpoint: Path):
    try:
        return torch.load(checkpoint, map_location='cpu', weights_only=True)
    except (pickle.UnpicklingError, RuntimeError) as exc:
        if _is_weights_only_globals_error(exc):
            return torch.load(checkpoint, map_location='cpu', weights_only=False)
        raise


def list_model_artifacts(checkpoint_path: str) -> list[str]:
    if not checkpoint_path or not str(checkpoint_path).strip():
        return []
    try:
        ckpt = Path(checkpoint_path).resolve()
        candidates_root = (get_settings().platform_data_dir / 'candidates').resolve()
    except (OSError, ValueError, RuntimeError):
        return []
    if ckpt.parent.is_relative_to(candidates_root):
        found: list[str] = []
        for name in ALLOWED_MODEL_ARTIFACTS:
            if name == 'best_model.pth':
                if ckpt.is_file():
                    found.append(name)
                continue
            artifact_path = (ckpt.parent / name).resolve()
            if artifact_path.is_relative_to(candidates_root) and artifact_path.is_file():
                found.append(name)
        return found
    if ckpt.is_file():
        return ['best_model.pth']
    return []


def resolve_model_artifact(checkpoint_path: str, artifact_name: str) -> Path:
    if artifact_name not in ALLOWED_MODEL_ARTIFACTS:
        raise HTTPException(status_code=404, detail='不支持的模型产物文件')
    if not checkpoint_path or not str(checkpoint_path).strip():
        raise HTTPException(status_code=404, detail='模型文件已缺失')
    try:
        ckpt = Path(checkpoint_path).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=404, detail='模型文件已缺失') from exc
    if artifact_name == 'best_model.pth':
        if ckpt.is_file():
            return ckpt
        raise HTTPException(status_code=404, detail='模型文件已缺失')
    candidates_root = (get_settings().platform_data_dir / 'candidates').resolve()
    if ckpt.parent.is_relative_to(candidates_root):
        artifact_path = (ckpt.parent / artifact_name).resolve()
        if artifact_path.is_relative_to(candidates_root) and artifact_path.is_file():
            return artifact_path
    raise HTTPException(status_code=404, detail='模型产物文件不存在')


def build_model_bundle_zip(model: ModelVersion, output_dir: Path | None = None) -> Path:
    if not model.checkpoint_path or not str(model.checkpoint_path).strip():
        raise HTTPException(status_code=410, detail='模型文件已缺失')
    ckpt = Path(model.checkpoint_path).resolve()
    if not ckpt.is_file():
        raise HTTPException(status_code=410, detail='模型文件已缺失')

    export_dir = (output_dir or (get_settings().platform_data_dir / 'exports')).resolve()
    export_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = export_dir / f'model_{model.id}.zip'
    temp_path = export_dir / f'model_{model.id}.{uuid.uuid4().hex[:8]}.zip.tmp'

    raw_metrics = _sanitize_json_value(model.metrics if isinstance(model.metrics, dict) else {})
    if not isinstance(raw_metrics, dict):
        raw_metrics = {}
    sibling_names = [
        name for name in list_model_artifacts(model.checkpoint_path)
        if name not in ('best_model.pth', 'model_manifest.json')
    ]

    checksums: dict[str, str] = {}
    try:
        with zipfile.ZipFile(temp_path, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
            archive.write(ckpt, 'best_model.pth')
            checksums['best_model.pth'] = sha256_file(ckpt)

            for name in sibling_names:
                sibling_path = resolve_model_artifact(model.checkpoint_path, name)
                archive.write(sibling_path, name)
                checksums[name] = sha256_file(sibling_path)

            if 'evaluation_report.json' not in checksums:
                if isinstance(raw_metrics.get('validation'), dict) or isinstance(raw_metrics.get('external_test'), dict):
                    synthesized_report = dict(raw_metrics)
                else:
                    synthesized_report = {
                        **raw_metrics,
                        'validation': dict(raw_metrics),
                    }
                synthesized_report.setdefault('data_manifest_hash', model.data_manifest_hash or '')
                report_bytes = json.dumps(synthesized_report, ensure_ascii=False, indent=2).encode('utf-8')
                archive.writestr('evaluation_report.json', report_bytes)
                checksums['evaluation_report.json'] = hashlib.sha256(report_bytes).hexdigest()

            raw_fmt = raw_metrics.get('format_version')
            manifest_payload = _sanitize_json_value({
                'version': model.version,
                'decision_threshold': float(model.decision_threshold),
                'temperature': float(model.temperature),
                'calibration_bias': _first_float(raw_metrics.get('calibration_bias'), default=0.0),
                'data_manifest_hash': model.data_manifest_hash or '',
                'format_version': int(raw_fmt) if raw_fmt is not None else None,
            })
            manifest_bytes = json.dumps(manifest_payload, ensure_ascii=False, indent=2).encode('utf-8')
            archive.writestr('model_manifest.json', manifest_bytes)
            checksums['model_manifest.json'] = hashlib.sha256(manifest_bytes).hexdigest()

            archive.writestr('SHA256SUMS.json', json.dumps(checksums, ensure_ascii=False, indent=2))
        os.replace(temp_path, bundle_path)
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
    return bundle_path


def _safe_extract(archive: zipfile.ZipFile, target: Path, max_files: int, max_uncompressed: int) -> None:
    members = archive.infolist()
    if len(members) > max_files:
        raise HTTPException(status_code=422, detail='候选包文件数量超过限制')
    if len({member.filename for member in members}) != len(members):
        raise HTTPException(status_code=422, detail='候选包包含重复文件名')
    total = 0
    for member in members:
        destination = (target / member.filename).resolve()
        if not member.filename or Path(member.filename).is_absolute() or not destination.is_relative_to(target.resolve()):
            raise HTTPException(status_code=422, detail='候选包包含非法路径')
        if stat.S_ISLNK(member.external_attr >> 16):
            raise HTTPException(status_code=422, detail='候选包不能包含符号链接')
        total += member.file_size
        if total > max_uncompressed:
            raise HTTPException(status_code=422, detail='候选包解压后体积超过限制')
    archive.extractall(target)


def _verify_sha256sums(target: Path) -> None:
    sums_path = target / 'SHA256SUMS.json'
    if not sums_path.is_file():
        return
    try:
        expected = json.loads(sums_path.read_text(encoding='utf-8'))
    except Exception as exc:
        raise HTTPException(status_code=422, detail='SHA256SUMS.json 无法解析') from exc
    for relative, digest in expected.items():
        path = target / relative
        if not path.is_file():
            raise HTTPException(status_code=422, detail=f'SHA256SUMS 缺少文件: {relative}')
        if sha256_file(path) != digest:
            raise HTTPException(status_code=422, detail=f'SHA256 不匹配: {relative}')


async def import_candidate(session: Session, upload: UploadFile, version: str | None) -> ModelVersion:
    if not upload.filename or not upload.filename.lower().endswith('.zip'):
        raise HTTPException(status_code=422, detail='候选模型必须使用 ZIP 包上传')
    settings = get_settings()
    root = settings.platform_data_dir / 'candidates'
    root.mkdir(parents=True, exist_ok=True)
    import_id = str(uuid.uuid4())
    archive_path = root / f'{import_id}.zip'
    max_bytes = settings.candidate_max_upload_mb * 1024 * 1024
    written = 0
    try:
        with archive_path.open('wb') as output:
            while block := await upload.read(1024 * 1024):
                written += len(block)
                if written > max_bytes:
                    raise HTTPException(status_code=413, detail='候选包超过上传大小限制')
                output.write(block)
        target = root / import_id
        target.mkdir()
    except Exception:
        archive_path.unlink(missing_ok=True)
        raise

    imported = False
    try:
        with zipfile.ZipFile(archive_path) as archive:
            _safe_extract(archive, target, settings.candidate_max_files, settings.candidate_max_uncompressed_mb * 1024 * 1024)
        _verify_sha256sums(target)
        checkpoint = target / 'best_model.pth'
        report_path = target / 'evaluation_report.json'
        if not checkpoint.is_file() or not report_path.is_file():
            raise HTTPException(status_code=422, detail='候选包必须包含 best_model.pth 和 evaluation_report.json')
        checkpoint_data = _load_checkpoint_safely(checkpoint)
        if not isinstance(checkpoint_data, dict) or 'model_state_dict' not in checkpoint_data:
            raise HTTPException(status_code=422, detail='checkpoint 缺少 model_state_dict')
        report = json.loads(report_path.read_text(encoding='utf-8'))
        if not isinstance(report, dict):
            raise HTTPException(status_code=422, detail='evaluation_report.json 必须是对象')
        manifest_path = target / 'model_manifest.json'
        manifest = json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.is_file() else {}
        if not isinstance(manifest, dict):
            raise HTTPException(status_code=422, detail='model_manifest.json 必须是对象')
        resolved_version = version or manifest.get('version') or f'candidate-{import_id[:8]}'
        if session.query(ModelVersion).filter_by(version=resolved_version).first():
            raise HTTPException(status_code=409, detail='模型版本已存在')

        metrics = report.get('external_test') or report.get('validation') or report
        sanitized_metrics = _sanitize_json_value(metrics)
        metrics_payload: dict = dict(sanitized_metrics) if isinstance(sanitized_metrics, dict) else {'value': sanitized_metrics}

        validation_metrics = report.get('validation') if isinstance(report.get('validation'), dict) else {}
        metrics_payload['calibration_bias'] = _first_float(
            checkpoint_data.get('calibration_bias'),
            manifest.get('calibration_bias'),
            validation_metrics.get('calibration_bias'),
            metrics_payload.get('calibration_bias'),
            default=0.0,
        )

        raw_format_version = checkpoint_data.get('format_version')
        if raw_format_version is None:
            raw_format_version = report.get('format_version')
        if raw_format_version is None:
            raw_format_version = manifest.get('format_version')
        if raw_format_version is None and 'model_config' in checkpoint_data:
            raw_format_version = 1
        if raw_format_version is not None:
            sanitized_fmt = _sanitize_json_value(raw_format_version)
            if sanitized_fmt is not None:
                metrics_payload['format_version'] = int(sanitized_fmt)

        if isinstance(report.get('validation'), dict):
            metrics_payload['validation'] = _sanitize_json_value(report['validation'])
        if isinstance(report.get('external_test'), dict):
            metrics_payload['external_test'] = _sanitize_json_value(report['external_test'])

        raw_noise = report.get('noise_filter')
        if raw_noise is None:
            raw_noise = checkpoint_data.get('noise_filter_summary')
        if isinstance(raw_noise, dict):
            metrics_payload['noise_filter'] = _normalize_noise_filter(raw_noise)
        elif raw_noise is not None:
            metrics_payload['noise_filter'] = _sanitize_json_value(raw_noise)

        for count_key in ('dynamic_high_loss_count', 'validation_error_count', 'external_test_error_count'):
            if report.get(count_key) is not None:
                sanitized_count = _sanitize_json_value(report[count_key])
                if sanitized_count is not None:
                    metrics_payload[count_key] = int(sanitized_count)

        metrics_payload['artifact_files'] = list_model_artifacts(str(checkpoint))
        metrics_payload = _sanitize_json_value(metrics_payload)

        decision_threshold = _first_float(
            checkpoint_data.get('decision_threshold'),
            manifest.get('decision_threshold'),
            validation_metrics.get('threshold'),
            default=0.5,
        )
        temperature = _first_float(
            checkpoint_data.get('temperature'),
            manifest.get('temperature'),
            validation_metrics.get('temperature'),
            default=1.0,
        )
        data_manifest_hash = str(
            checkpoint_data.get('data_manifest_hash')
            or manifest.get('data_manifest_hash')
            or report.get('data_manifest_hash')
            or ''
        )

        candidate = ModelVersion(
            version=resolved_version,
            status='candidate',
            checkpoint_path=str(checkpoint),
            decision_threshold=decision_threshold,
            temperature=temperature,
            metrics=metrics_payload,
            data_manifest_hash=data_manifest_hash,
        )
        session.add(candidate)
        session.commit()
        imported = True
        return candidate
    except zipfile.BadZipFile as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail='候选包不是有效 ZIP') from exc
    except HTTPException:
        session.rollback()
        raise
    except Exception as exc:
        session.rollback()
        raise HTTPException(status_code=422, detail=f'候选包校验失败: {exc}') from exc
    finally:
        archive_path.unlink(missing_ok=True)
        if not imported:
            shutil.rmtree(target, ignore_errors=True)
