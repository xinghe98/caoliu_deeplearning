import asyncio
import csv
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi import HTTPException, UploadFile

from dataset import load_training_package
from pack_candidate import pack_candidate
from platform_app.candidates import (
    ALLOWED_MODEL_ARTIFACTS,
    build_model_bundle_zip,
    import_candidate,
    list_model_artifacts,
    resolve_model_artifact,
    sha256_file,
)
from platform_app.config import clear_settings_cache
from platform_app.database import SessionLocal
from platform_app.default_model import ensure_default_model
from platform_app.models import ContentItem, LabelEvent, MediaAsset, ModelVersion
from platform_app.training import create_snapshot
from tests.conftest import make_image


def _seed_labeled_content(
    session,
    *,
    key: str,
    label: int,
    media_paths: list[Path],
    dataset_role: str = 'production',
) -> ContentItem:
    item = ContentItem(
        content_key=f'btih:{key}',
        content_group_id=f'btih:{key}',
        title_raw=f'title-{key}',
        title_clean=f'title-{key}',
        magnet_uri=f'magnet:?xt=urn:btih:{key}',
        info_hash=key[:40].ljust(40, '0'),
        status='ready',
        dataset_role=dataset_role,
        current_label=label,
    )
    session.add(item)
    session.flush()
    for ordinal, path in enumerate(media_paths, start=1):
        session.add(MediaAsset(
            content_id=item.id,
            source_path=str(path),
            ordinal=ordinal,
            status='ready',
        ))
    session.add(LabelEvent(content_id=item.id, label=label, source='explicit_web'))
    session.commit()
    return item


def test_create_snapshot_filters_corrupt_images_and_writes_v3_config(platform_env):
    media_root = platform_env['media_root']
    pos_valid = make_image(media_root / 'pos_valid.jpg', color=(220, 40, 40))
    pos_corrupt_sibling = media_root / 'pos_corrupt_sibling.jpg'
    pos_corrupt_sibling.write_bytes(b'not-a-valid-jpeg')

    neg_valid = make_image(media_root / 'neg_valid.jpg', color=(40, 40, 220))
    zero_byte = media_root / 'zero_byte.jpg'
    zero_byte.write_bytes(b'')

    ext_valid = make_image(media_root / 'ext_valid.jpg', color=(40, 220, 40))

    with SessionLocal() as session:
        pos_item = _seed_labeled_content(
            session,
            key='1111111111111111111111111111111111111111',
            label=1,
            media_paths=[pos_valid, pos_corrupt_sibling],
        )
        neg_item = _seed_labeled_content(
            session,
            key='2222222222222222222222222222222222222222',
            label=0,
            media_paths=[neg_valid],
        )
        corrupt_only_item = _seed_labeled_content(
            session,
            key='3333333333333333333333333333333333333333',
            label=1,
            media_paths=[zero_byte],
        )
        ext_item = _seed_labeled_content(
            session,
            key='4444444444444444444444444444444444444444',
            label=1,
            media_paths=[ext_valid],
            dataset_role='external_test',
        )

        pos_id = pos_item.id
        neg_id = neg_item.id
        corrupt_id = corrupt_only_item.id
        ext_id = ext_item.id

        snap_default = create_snapshot(session)
        assert snap_default.status == 'ready'
        assert snap_default.sample_count == 2
        assert snap_default.positive_count == 1
        assert snap_default.negative_count == 1

        with zipfile.ZipFile(snap_default.archive_path) as zf:
            names = set(zf.namelist())
            config_meta = json.loads(zf.read('config.json').decode('utf-8'))
            readme_text = zf.read('README_TRAINING.md').decode('utf-8')
            manifest_rows = list(csv.DictReader(io.StringIO(zf.read('manifest.csv').decode('utf-8-sig'))))

        assert config_meta['format_version'] == 3
        assert config_meta['snapshot_id'] == snap_default.id
        assert config_meta['manifest_hash'] == snap_default.manifest_hash
        assert config_meta['sample_count'] == 2
        assert config_meta['positive_count'] == 1
        assert config_meta['negative_count'] == 1
        assert config_meta['include_external'] is False
        assert config_meta['image_root'] == 'images'
        assert sum(config_meta['split_summary'].values()) == 2
        assert config_meta['split_summary']['external_test'] == 0

        assert 'train.py --package' in readme_text
        assert 'merge_datasets.py' in readme_text
        assert 'pack_candidate.py' in readme_text

        exported_ids = {row['content_id'] for row in manifest_rows}
        assert exported_ids == {pos_id, neg_id}
        assert corrupt_id not in exported_ids
        assert ext_id not in exported_ids
        assert f'images/{pos_id}/image_01.jpg' in names
        assert f'images/{pos_id}/image_02.jpg' not in names

        # Downstream TrainingPackage loader must read the exported ZIP cleanly.
        with load_training_package(snap_default.archive_path) as pkg:
            assert len(pkg.dataframe) == 2

        # Snapshot with include_external=True includes external_test samples.
        snap_with_ext = create_snapshot(session, include_external=True)
        assert snap_with_ext.sample_count == 3
        assert snap_with_ext.positive_count == 2
        assert snap_with_ext.negative_count == 1

        with zipfile.ZipFile(snap_with_ext.archive_path) as zf:
            config_ext = json.loads(zf.read('config.json').decode('utf-8'))
        assert config_ext['include_external'] is True
        assert config_ext['sample_count'] == 3
        assert config_ext['split_summary']['external_test'] == 1


def test_import_candidate_v3_package_with_numpy_scalars_and_diagnostics(platform_env, tmp_path):
    run_dir = tmp_path / 'run_v3'
    run_dir.mkdir()

    val_metrics = {
        'loss': np.float32(0.4125),
        'log_loss': np.float64(0.389),
        'pr_auc': np.float64(0.884),
        'roc_auc': np.float64(0.912),
        'precision': np.float64(0.833),
        'recall': np.float64(0.769),
        'ece': np.float64(0.031),
        'brier': np.float64(0.118),
        'temperature': np.float32(1.35),
        'calibration_bias': np.float32(-0.22),
        'threshold': np.float32(0.57),
        'nan_metric': float('nan'),
    }
    noise_summary = {
        'applied': np.bool_(True),
        'reason': 'ok',
        'oof_roc_auc': np.float64(0.812),
        'total': np.int64(120),
        'excluded': np.int64(6),
        'excluded_pos': np.int64(2),
        'excluded_neg': np.int64(4),
        'downweighted': np.int64(5),
    }
    checkpoint_payload = {
        'format_version': 3,
        'epoch': np.int64(7),
        'model_state_dict': {'head.weight': torch.tensor([[0.5, -0.25]])},
        'model_config': {'IMAGE_SIZE': 224, 'MAX_IMAGES_PER_VIDEO': 5},
        'data_manifest_hash': 'hash_v3_snapshot',
        'metrics': val_metrics,
        'decision_threshold': np.float32(0.57),
        'temperature': np.float32(1.35),
        'calibration_bias': np.float32(-0.22),
        'noise_filter_summary': noise_summary,
    }
    torch.save(checkpoint_payload, run_dir / 'best_model.pth')

    evaluation_report = {
        'format_version': 3,
        'validation': {
            'loss': 0.4125,
            'log_loss': 0.389,
            'pr_auc': 0.884,
            'roc_auc': 0.912,
            'precision': 0.833,
            'recall': 0.769,
            'ece': 0.031,
            'brier': 0.118,
            'temperature': 1.35,
            'calibration_bias': -0.22,
            'threshold': 0.57,
        },
        'external_test': {
            'pr_auc': 0.861,
            'roc_auc': 0.895,
            'precision': 0.812,
            'recall': 0.74,
            'ece': 0.042,
        },
        'noise_filter': {
            'applied': True,
            'reason': 'ok',
            'oof_roc_auc': 0.812,
            'total': 120,
            'excluded': 6,
            'excluded_pos': 2,
            'excluded_neg': 4,
            'downweighted': 5,
        },
        'dynamic_high_loss_count': 4,
        'validation_error_count': 7,
        'external_test_error_count': 3,
        'data_manifest_hash': 'hash_v3_snapshot',
        'run_id': 'v3-candidate-01',
    }
    (run_dir / 'evaluation_report.json').write_text(
        json.dumps(evaluation_report, ensure_ascii=False, indent=2),
        encoding='utf-8',
    )
    (run_dir / 'suspected_label_errors.csv').write_text(
        'video_id,given_label,self_confidence,action\nv1,1,0.08,excluded\n',
        encoding='utf-8-sig',
    )
    (run_dir / 'dynamic_high_loss_samples.csv').write_text(
        'video_id,label,ema_loss\nv2,0,1.45\n',
        encoding='utf-8-sig',
    )
    (run_dir / 'validation_error_cases.csv').write_text(
        'video_id,true_label,prediction,probability\nv3,1,0,0.22\n',
        encoding='utf-8-sig',
    )
    make_image(run_dir / 'training_history.png', size=(64, 64))

    candidate_zip = tmp_path / 'candidate_v3.zip'
    pack_candidate(run_dir, candidate_zip, run_id='v3-candidate-01')

    with candidate_zip.open('rb') as raw_file:
        upload = UploadFile(filename='candidate_v3.zip', file=raw_file)
        with SessionLocal() as session:
            model = asyncio.run(import_candidate(session, upload, version=None))
            session.refresh(model)
            model_id = model.id
            ckpt_path = model.checkpoint_path
            metrics = dict(model.metrics)

    assert model.version == 'v3-candidate-01'
    assert model.status == 'candidate'
    assert pytest.approx(model.decision_threshold, rel=1e-5) == 0.57
    assert pytest.approx(model.temperature, rel=1e-5) == 1.35
    assert model.data_manifest_hash == 'hash_v3_snapshot'

    # Top-level backward-compatible metrics (from external_test when present) + v3 enrichments.
    assert pytest.approx(metrics['pr_auc'], rel=1e-5) == 0.861
    assert pytest.approx(metrics['calibration_bias'], rel=1e-5) == -0.22
    assert metrics['format_version'] == 3
    assert metrics['dynamic_high_loss_count'] == 4
    assert metrics['validation_error_count'] == 7
    assert metrics['external_test_error_count'] == 3
    assert pytest.approx(metrics['validation']['loss'], rel=1e-5) == 0.4125
    assert pytest.approx(metrics['external_test']['roc_auc'], rel=1e-5) == 0.895
    assert metrics['noise_filter']['applied'] is True
    assert metrics['noise_filter']['enabled'] is True
    assert metrics['noise_filter']['excluded'] == 6
    assert metrics['noise_filter']['removed_count'] == 6
    assert metrics['noise_filter']['suspected_count'] == 11
    assert metrics['noise_filter']['total_train_samples'] == 120

    expected_artifacts = [
        'best_model.pth',
        'evaluation_report.json',
        'model_manifest.json',
        'training_history.png',
        'validation_error_cases.csv',
        'suspected_label_errors.csv',
        'dynamic_high_loss_samples.csv',
    ]
    assert metrics['artifact_files'] == expected_artifacts
    assert list_model_artifacts(ckpt_path) == expected_artifacts
    assert all(name in ALLOWED_MODEL_ARTIFACTS for name in expected_artifacts)

    # Resolve valid artifacts & reject traversal or unknown names.
    resolved_suspects = resolve_model_artifact(ckpt_path, 'suspected_label_errors.csv')
    assert resolved_suspects.is_file()
    assert 'excluded' in resolved_suspects.read_text(encoding='utf-8-sig')

    for bad_name in ('../secret.txt', '../../best_model.pth', 'arbitrary.txt', 'sub/evaluation_report.json'):
        with pytest.raises(HTTPException) as exc_info:
            resolve_model_artifact(ckpt_path, bad_name)
        assert exc_info.value.status_code == 404

    with pytest.raises(HTTPException) as missing_exc:
        resolve_model_artifact(ckpt_path, 'external_test_predictions.csv')
    assert missing_exc.value.status_code == 404

    # Export full model bundle ZIP and verify SHA256SUMS + fresh manifest.
    with SessionLocal() as session:
        db_model = session.get(ModelVersion, model_id)
        bundle_zip = build_model_bundle_zip(db_model)

    assert bundle_zip.is_file()
    extract_check = tmp_path / 'bundle_check'
    extract_check.mkdir()
    with zipfile.ZipFile(bundle_zip) as zf:
        zf.extractall(extract_check)
        sums = json.loads(zf.read('SHA256SUMS.json').decode('utf-8'))
        exported_manifest = json.loads(zf.read('model_manifest.json').decode('utf-8'))

    assert exported_manifest['version'] == 'v3-candidate-01'
    assert exported_manifest['format_version'] == 3
    assert pytest.approx(exported_manifest['calibration_bias'], rel=1e-5) == -0.22
    assert 'suspected_label_errors.csv' in sums
    assert 'dynamic_high_loss_samples.csv' in sums
    for rel_name, digest in sums.items():
        assert sha256_file(extract_check / rel_name) == digest


def test_minimal_checkpoint_leaves_format_version_unset_and_bundle_synthesizes_report(platform_env, tmp_path):
    # Minimal mock candidate without format_version/model_config keeps format_version unset.
    minimal_zip = tmp_path / 'minimal.zip'
    ckpt_file = tmp_path / 'minimal_best.pth'
    torch.save({'model_state_dict': {'w': torch.tensor([1.0])}}, ckpt_file)
    with zipfile.ZipFile(minimal_zip, 'w') as zf:
        zf.write(ckpt_file, 'best_model.pth')
        zf.writestr('evaluation_report.json', json.dumps({'validation': {'pr_auc': 0.75}}))

    with minimal_zip.open('rb') as handle:
        upload = UploadFile(filename='minimal.zip', file=handle)
        with SessionLocal() as session:
            cand = asyncio.run(import_candidate(session, upload, version='minimal-cand'))
            assert 'format_version' not in cand.metrics
            assert cand.metrics['calibration_bias'] == 0.0

    # Standalone model outside candidates/ exposes only best_model.pth and synthesizes evaluation_report.json on bundle export.
    standalone_ckpt = tmp_path / 'standalone.pth'
    torch.save({'model_state_dict': {'w': torch.tensor([2.0])}}, standalone_ckpt)
    # Even if an unrelated evaluation_report.json sits next to standalone_ckpt outside candidates/, it must not be exposed.
    (tmp_path / 'evaluation_report.json').write_text('{"secret": true}', encoding='utf-8')

    assert list_model_artifacts(str(standalone_ckpt)) == ['best_model.pth']
    assert resolve_model_artifact(str(standalone_ckpt), 'best_model.pth') == standalone_ckpt.resolve()
    with pytest.raises(HTTPException) as exc_info:
        resolve_model_artifact(str(standalone_ckpt), 'evaluation_report.json')
    assert exc_info.value.status_code == 404

    with SessionLocal() as session:
        standalone_model = ModelVersion(
            version='standalone-v3',
            status='candidate',
            checkpoint_path=str(standalone_ckpt),
            decision_threshold=0.61,
            temperature=1.15,
            metrics={'pr_auc': 0.82, 'calibration_bias': 0.12, 'format_version': 3},
            data_manifest_hash='standalone_hash',
        )
        session.add(standalone_model)
        session.commit()
        session.refresh(standalone_model)

        bundle = build_model_bundle_zip(standalone_model, output_dir=tmp_path / 'exports')
        with zipfile.ZipFile(bundle) as zf:
            synth_report = json.loads(zf.read('evaluation_report.json').decode('utf-8'))
            synth_manifest = json.loads(zf.read('model_manifest.json').decode('utf-8'))
        assert 'secret' not in synth_report
        assert synth_report['validation']['pr_auc'] == 0.82
        assert synth_manifest['calibration_bias'] == 0.12
        assert synth_manifest['format_version'] == 3

        standalone_ckpt.unlink()
        assert list_model_artifacts(str(standalone_ckpt)) == []
        with pytest.raises(HTTPException) as gone_exc:
            build_model_bundle_zip(standalone_model, output_dir=tmp_path / 'exports')
        assert gone_exc.value.status_code == 410


def test_default_model_extracts_v3_format_and_noise_filter(platform_env, monkeypatch, tmp_path):
    ckpt_path = tmp_path / 'default_v3.pth'
    torch.save(
        {
            'format_version': np.int64(3),
            'model_config': {'IMAGE_SIZE': 224},
            'model_state_dict': {'w': torch.tensor([1.0])},
            'decision_threshold': np.float32(0.58),
            'temperature': np.float32(1.25),
            'calibration_bias': np.float32(-0.18),
            'data_manifest_hash': 'default_v3_hash',
            'metrics': {'loss': np.float32(0.39), 'pr_auc': np.float64(0.89)},
            'noise_filter_summary': {
                'applied': np.bool_(True),
                'total': np.int64(100),
                'excluded': np.int64(4),
                'downweighted': np.int64(3),
            },
        },
        ckpt_path,
    )
    monkeypatch.setenv('DEFAULT_MODEL_PATH', str(ckpt_path))
    monkeypatch.setenv('DEFAULT_MODEL_VERSION', 'default-v3')
    clear_settings_cache()

    with SessionLocal() as session:
        model = ensure_default_model(session)
        assert model is not None
        assert model.version == 'default-v3'
        assert pytest.approx(model.decision_threshold, rel=1e-5) == 0.58
        assert pytest.approx(model.temperature, rel=1e-5) == 1.25
        assert model.metrics['format_version'] == 3
        assert pytest.approx(model.metrics['calibration_bias'], rel=1e-5) == -0.18
        assert model.metrics['noise_filter']['excluded'] == 4
        assert model.metrics['noise_filter']['removed_count'] == 4
        assert model.metrics['noise_filter']['suspected_count'] == 7
