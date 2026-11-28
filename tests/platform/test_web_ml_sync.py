import io
import json
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import delete, select
import torch

import api
from platform_app.config import clear_settings_cache
import platform_app.main as platform_main
from platform_app.database import SessionLocal
from platform_app.models import ContentItem, Job, ModelVersion, Prediction, TrainingSnapshot
from platform_app.requeue_predictions import requeue as cli_requeue
from tests.conftest import make_image


def _ingest_item(auth_client, media_root: Path, slug: str) -> str:
    image = make_image(media_root / f'{slug}.jpg')
    res = auth_client.post(
        '/api/v1/ingest/content',
        headers={'X-Ingest-Key': 'test-ingest-key'},
        json={
            'content_key': f'url:{slug}',
            'source_url': f'https://example.com/{slug}',
            'title_raw': slug,
            'title_clean': slug,
            'media': [{'source_path': str(image), 'ordinal': 1}],
        },
    )
    assert res.status_code == 201, res.text
    return res.json()['content_id']


def test_job_stats_scored_contents_tracks_active_model_and_content_prediction(auth_client, platform_env, monkeypatch):
    monkeypatch.setenv('DEFAULT_MODEL_PATH', '')
    clear_settings_cache()

    c1 = _ingest_item(auth_client, platform_env['media_root'], 'stats-1')
    c2 = _ingest_item(auth_client, platform_env['media_root'], 'stats-2')

    old_ckpt = platform_env['data_dir'] / 'old_v3.pth'
    new_ckpt = platform_env['data_dir'] / 'new_v3.pth'
    old_ckpt.write_bytes(b'old')
    new_ckpt.write_bytes(b'new')

    with SessionLocal() as session:
        session.execute(delete(Job))
        session.execute(delete(ModelVersion))
        old_m = ModelVersion(
            version='old-v3',
            status='archived',
            checkpoint_path=str(old_ckpt),
            decision_threshold=0.6,
            temperature=1.1,
            metrics={'format_version': 3, 'calibration_bias': -0.2},
        )
        session.add(old_m)
        session.add_all([
            Prediction(content_id=c1, model_version='old-v3', probability=0.8, decision_threshold=0.6, prediction=1),
            Prediction(content_id=c2, model_version='old-v3', probability=0.2, decision_threshold=0.6, prediction=0),
        ])
        session.commit()

    # No active model -> scored_contents MUST be 0 despite historical archived predictions.
    stats_no_active = auth_client.get('/api/v1/jobs/stats')
    assert stats_no_active.status_code == 200
    assert stats_no_active.json()['active_model_version'] is None
    assert stats_no_active.json()['predictions_total'] == 2
    assert stats_no_active.json()['scored_contents'] == 0

    with SessionLocal() as session:
        new_m = ModelVersion(
            version='new-v3',
            status='active',
            checkpoint_path=str(new_ckpt),
            decision_threshold=0.55,
            temperature=1.25,
            metrics={'format_version': 3, 'calibration_bias': 0.15},
        )
        session.add(new_m)
        session.add(
            Prediction(content_id=c1, model_version='new-v3', probability=0.72, decision_threshold=0.55, prediction=1)
        )
        session.commit()

    stats_active = auth_client.get('/api/v1/jobs/stats')
    assert stats_active.status_code == 200
    body = stats_active.json()
    assert body['active_model_version'] == 'new-v3'
    assert body['predictions_total'] == 3
    assert body['scored_contents'] == 1

    detail_c1 = auth_client.get(f'/api/v1/contents/{c1}').json()
    detail_c2 = auth_client.get(f'/api/v1/contents/{c2}').json()
    assert detail_c1['prediction'] == 1
    assert detail_c1['decision_threshold'] == 0.55
    assert detail_c2['prediction'] is None


def test_requeue_endpoint_and_cli_compatibility(auth_client, platform_env, monkeypatch):
    monkeypatch.setenv('DEFAULT_MODEL_PATH', '')
    clear_settings_cache()

    c1 = _ingest_item(auth_client, platform_env['media_root'], 'rq-1')
    c2 = _ingest_item(auth_client, platform_env['media_root'], 'rq-2')
    c3 = _ingest_item(auth_client, platform_env['media_root'], 'rq-3')

    with SessionLocal() as session:
        session.execute(delete(Job))
        session.execute(delete(ModelVersion))
        session.commit()

    no_model = auth_client.post('/api/v1/jobs/requeue', json={'only_missing': True})
    assert no_model.status_code == 409

    ckpt = platform_env['data_dir'] / 'active.pth'
    ckpt.write_bytes(b'ckpt')
    with SessionLocal() as session:
        session.add(ModelVersion(
            version='active-v3',
            status='active',
            checkpoint_path=str(ckpt),
            metrics={'format_version': 3},
        ))
        # c1 already scored; c2 already has an unassigned pending job (model_version=None)
        session.add(Prediction(content_id=c1, model_version='active-v3', probability=0.9, prediction=1))
        session.add(Job(job_type='predict', status='pending', payload={'content_id': c2}))
        session.commit()

    # only_missing=True should only queue c3 (skipping c1 scored & c2 pending)
    res_missing = auth_client.post('/api/v1/jobs/requeue', json={'only_missing': True})
    assert res_missing.status_code == 200
    assert res_missing.json() == {
        'queued': 1,
        'skipped': 2,
        'pending_jobs': 2,
        'model_version': 'active-v3',
    }

    # Clear pending jobs, then only_missing=False with limit=2 should queue 2 items even if c1 was scored
    with SessionLocal() as session:
        session.execute(delete(Job))
        session.commit()

    res_all = auth_client.post('/api/v1/jobs/requeue', json={'only_missing': False, 'limit': 2})
    assert res_all.status_code == 200
    assert res_all.json() == {
        'queued': 2,
        'skipped': 0,
        'pending_jobs': 2,
        'model_version': 'active-v3',
    }

    # CLI helper backward compatibility ('model' key)
    cli_stats = cli_requeue(only_missing=False)
    assert cli_stats['queued'] == 1
    assert cli_stats['skipped'] == 2
    assert cli_stats['pending_jobs'] == 3
    assert cli_stats['model'] == 'active-v3'


def test_online_predict_endpoint_validation_and_calibration(auth_client, platform_env, monkeypatch):
    ckpt = platform_env['data_dir'] / 'online_v3.pth'
    ckpt.write_bytes(b'v3')
    cand_ckpt = platform_env['data_dir'] / 'cand_v3.pth'
    cand_ckpt.write_bytes(b'cand')

    registered = auth_client.post('/api/v1/models', json={
        'version': 'online-active',
        'checkpoint_path': str(ckpt),
        'decision_threshold': 0.58,
        'temperature': 1.35,
        'calibration_bias': -0.25,
        'metrics': {'format_version': 3, 'pr_auc': 0.88},
        'data_manifest_hash': 'hash1',
    })
    assert registered.status_code == 201
    assert registered.json()['calibration_bias'] == -0.25
    assert registered.json()['format_version'] == 3
    active_id = registered.json()['id']
    assert auth_client.post(f'/api/v1/models/{active_id}/activate').status_code == 200

    cand_reg = auth_client.post('/api/v1/models', json={
        'version': 'online-cand',
        'checkpoint_path': str(cand_ckpt),
        'decision_threshold': 0.62,
        'temperature': 1.15,
        'calibration_bias': 0.42,
        'metrics': {'format_version': 3, 'pr_auc': 0.91},
        'data_manifest_hash': 'hash2',
    })
    assert cand_reg.status_code == 201

    class FakePredictor:
        def __init__(self, model_path):
            self.model_path = model_path
            self.temperature = 1.0
            self.calibration_bias = 0.0
            self.decision_threshold = 0.5

        def predict_from_paths(self, paths, title):
            assert len(paths) == 1
            assert Path(paths[0]).is_file()
            prob = 0.74 if 'good' in title else 0.31
            is_good = prob >= self.decision_threshold
            return {
                'probability': prob,
                'prediction': 1 if is_good else 0,
                'label': '好看' if is_good else '不好看',
                'confidence': prob if is_good else (1.0 - prob),
                'decision_threshold': self.decision_threshold,
            }

    platform_main._web_model_manager.invalidate()
    monkeypatch.setattr('predict.Predictor', FakePredictor)

    img_path = make_image(platform_env['media_root'] / 'upload_test.png')
    img_bytes = img_path.read_bytes()

    # Bad extension -> 422
    bad_ext = auth_client.post(
        '/api/v1/models/predict',
        files=[('files', ('note.txt', b'hello', 'text/plain'))],
        data={'title': 'test'},
    )
    assert bad_ext.status_code == 422

    # Active model prediction
    ok_active = auth_client.post(
        '/api/v1/models/predict',
        files=[('files', ('thumb.png', img_bytes, 'image/png'))],
        data={'title': 'good video'},
    )
    assert ok_active.status_code == 200, ok_active.text
    assert ok_active.json() == {
        'probability': 0.74,
        'prediction': 1,
        'label': '好看',
        'confidence': 0.74,
        'decision_threshold': 0.58,
        'temperature': 1.35,
        'calibration_bias': -0.25,
        'model_version': 'online-active',
    }

    # Explicit candidate version prediction
    ok_cand = auth_client.post(
        '/api/v1/models/predict',
        files=[('files', ('thumb.png', img_bytes, 'image/png'))],
        data={'title': 'ordinary', 'version': 'online-cand'},
    )
    assert ok_cand.status_code == 200
    assert ok_cand.json()['model_version'] == 'online-cand'
    assert ok_cand.json()['decision_threshold'] == 0.62
    assert ok_cand.json()['temperature'] == 1.15
    assert ok_cand.json()['calibration_bias'] == 0.42
    assert ok_cand.json()['prediction'] == 0

    # Unknown version -> 422
    missing_ver = auth_client.post(
        '/api/v1/models/predict',
        files=[('files', ('thumb.png', img_bytes, 'image/png'))],
        data={'version': 'does-not-exist'},
    )
    assert missing_ver.status_code == 422
    platform_main._web_model_manager.invalidate()


def test_v3_candidate_comparison_warnings_blocks_and_activate_guard(auth_client, platform_env):
    act_ckpt = platform_env['data_dir'] / 'act_v3.pth'
    legacy_ckpt = platform_env['data_dir'] / 'cand_v2.pth'
    uncal_ckpt = platform_env['data_dir'] / 'cand_uncal_v3.pth'
    for path in (act_ckpt, legacy_ckpt, uncal_ckpt):
        path.write_bytes(b'ckpt')

    with SessionLocal() as session:
        session.execute(delete(ModelVersion))
        active = ModelVersion(
            version='base-v3',
            status='active',
            checkpoint_path=str(act_ckpt),
            metrics={'format_version': 3, 'pr_auc': 0.85, 'log_loss': 0.40, 'ece': 0.04},
            data_manifest_hash='manifest-ok',
        )
        legacy_cand = ModelVersion(
            version='legacy-v2',
            status='candidate',
            checkpoint_path=str(legacy_ckpt),
            metrics={'format_version': 2, 'pr_auc': 0.88, 'log_loss': 0.39, 'ece': 0.03},
            data_manifest_hash='manifest-ok',
        )
        uncal_cand = ModelVersion(
            version='uncal-v3',
            status='candidate',
            checkpoint_path=str(uncal_ckpt),
            metrics={'format_version': 3, 'pr_auc': 0.86, 'log_loss': 0.52, 'ece': 0.12},
            data_manifest_hash='manifest-ok',
        )
        session.add_all([active, legacy_cand, uncal_cand])
        session.commit()
        legacy_id = legacy_cand.id
        uncal_id = uncal_cand.id

    comp_legacy = auth_client.get(f'/api/v1/training/candidates/{legacy_id}/comparison')
    assert comp_legacy.status_code == 200
    assert '候选模型 checkpoint 版本低于 v3，推理器不兼容' in comp_legacy.json()['hard_blocks']

    act_legacy = auth_client.post(f'/api/v1/models/{legacy_id}/activate?force=true')
    assert act_legacy.status_code == 422
    assert '低于 v3' in act_legacy.json()['detail']

    with SessionLocal() as session:
        archived_legacy = ModelVersion(
            version='archived-legacy-v1',
            status='archived',
            checkpoint_path=str(legacy_ckpt),
            metrics={'format_version': 1},
            data_manifest_hash='manifest-ok',
        )
        session.add(archived_legacy)
        session.commit()
        archived_legacy_id = archived_legacy.id

    rb_legacy = auth_client.post(f'/api/v1/models/{archived_legacy_id}/rollback')
    assert rb_legacy.status_code == 422
    assert '低于 v3' in rb_legacy.json()['detail']
    assert auth_client.get('/api/v1/jobs/stats').json()['active_model_version'] == 'base-v3'

    comp_uncal = auth_client.get(f'/api/v1/training/candidates/{uncal_id}/comparison')
    assert comp_uncal.status_code == 200
    warnings = comp_uncal.json()['warnings']
    assert '候选模型的校准 LogLoss 高于当前模型超过 0.05' in warnings
    assert '候选模型的校准误差 (ECE) 高于当前模型超过 0.05' in warnings
    assert comp_uncal.json()['hard_blocks'] == []


def test_model_bundle_and_artifact_downloads_and_snapshot_guards(auth_client, platform_env):
    cand_dir = platform_env['data_dir'] / 'candidates' / 'cand-bundle-1'
    cand_dir.mkdir(parents=True)
    ckpt_path = cand_dir / 'best_model.pth'
    torch.save(
        {
            'model_state_dict': {'w': torch.tensor([1.0])},
            'format_version': 3,
            'decision_threshold': 0.55,
            'temperature': 1.2,
            'calibration_bias': -0.1,
        },
        ckpt_path,
    )
    (cand_dir / 'evaluation_report.json').write_text(
        json.dumps({'validation': {'pr_auc': 0.91}}),
        encoding='utf-8',
    )
    (cand_dir / 'suspected_label_errors.csv').write_text('video_id,label\nv1,1\n', encoding='utf-8')
    png_path = make_image(cand_dir / 'training_history.png')

    with SessionLocal() as session:
        model = ModelVersion(
            version='cand-bundle-v3',
            status='candidate',
            checkpoint_path=str(ckpt_path),
            decision_threshold=0.55,
            temperature=1.2,
            metrics={'format_version': 3, 'calibration_bias': -0.1, 'pr_auc': 0.91},
            data_manifest_hash='abc123',
        )
        building_snap = TrainingSnapshot(
            status='building',
            sample_count=2,
            positive_count=1,
            negative_count=1,
            manifest_hash='snap-building',
            archive_path='',
        )
        session.add_all([model, building_snap])
        session.commit()
        model_id = model.id
        building_snap_id = building_snap.id

    # Snapshot status != 'ready' guard -> 409
    snap_dl = auth_client.get(f'/api/v1/training/snapshots/{building_snap_id}/download')
    assert snap_dl.status_code == 409
    assert snap_dl.json()['detail'] == '训练快照正在构建中'

    # ModelRead exposes artifact_files
    models_list = auth_client.get('/api/v1/models').json()
    matched = next(item for item in models_list if item['id'] == model_id)
    assert 'best_model.pth' in matched['artifact_files']
    assert 'evaluation_report.json' in matched['artifact_files']
    assert 'suspected_label_errors.csv' in matched['artifact_files']
    assert 'training_history.png' in matched['artifact_files']

    # Bundle ZIP download
    bundle_res = auth_client.get(f'/api/v1/models/{model_id}/download')
    assert bundle_res.status_code == 200
    assert bundle_res.headers['content-type'] == 'application/zip'
    with zipfile.ZipFile(io.BytesIO(bundle_res.content)) as zf:
        names = set(zf.namelist())
        assert 'best_model.pth' in names
        assert 'model_manifest.json' in names
        assert 'SHA256SUMS.json' in names

    # Individual artifacts + security checks
    csv_res = auth_client.get(f'/api/v1/models/{model_id}/artifacts/suspected_label_errors.csv')
    assert csv_res.status_code == 200
    assert csv_res.headers['content-type'].startswith('text/csv')
    assert 'cand-bundle-v3_suspected_label_errors.csv' in csv_res.headers.get('content-disposition', '')

    png_res = auth_client.get(f'/api/v1/models/{model_id}/artifacts/training_history.png')
    assert png_res.status_code == 200
    assert png_res.headers['content-type'] == 'image/png'
    assert png_res.content == png_path.read_bytes()
    assert 'attachment' not in png_res.headers.get('content-disposition', '')

    disallowed = auth_client.get(f'/api/v1/models/{model_id}/artifacts/evil.sh')
    assert disallowed.status_code == 404

    # Snapshot creation with JSON {"include_external": true} and split_summary reading
    pos_id = _ingest_item(auth_client, platform_env['media_root'], 'snap-pos')
    neg_id = _ingest_item(auth_client, platform_env['media_root'], 'snap-neg')
    ext_id = _ingest_item(auth_client, platform_env['media_root'], 'snap-ext')
    with SessionLocal() as session:
        ext_item = session.get(ContentItem, ext_id)
        ext_item.dataset_role = 'external_test'
        session.commit()
    assert auth_client.post(f'/api/v1/contents/{pos_id}/label', json={'label': 1}).status_code == 200
    assert auth_client.post(f'/api/v1/contents/{neg_id}/label', json={'label': 0}).status_code == 200
    assert auth_client.post(f'/api/v1/contents/{ext_id}/label', json={'label': 1}).status_code == 200

    snap_no_ext = auth_client.post('/api/v1/training/snapshots', json={'include_external': False})
    assert snap_no_ext.status_code == 201
    assert snap_no_ext.json()['sample_count'] == 2
    assert sum(snap_no_ext.json()['split_summary'].values()) == 2

    snap_with_ext = auth_client.post('/api/v1/training/snapshots', json={'include_external': True})
    assert snap_with_ext.status_code == 201
    assert snap_with_ext.json()['sample_count'] == 3
    assert snap_with_ext.json()['split_summary'].get('external_test') == 1


def test_standalone_api_exposes_temperature_calibration_bias_and_model_endpoint(monkeypatch):
    monkeypatch.setenv('API_KEY', 'standalone-secret')
    monkeypatch.delenv('ALLOW_UNAUTHENTICATED_API', raising=False)

    class DummyStandalonePredictor:
        temperature = 1.42
        calibration_bias = -0.33
        decision_threshold = 0.61
        model_version = 3

        def predict(self, folder_path, title):
            return {
                'probability': 0.78,
                'probability_good': 0.78,
                'probability_bad': 0.22,
                'prediction': 1,
                'label': '好看',
                'confidence': 0.78,
                'decision_threshold': self.decision_threshold,
                'model_version': self.model_version,
            }

        def predict_batch(self, video_list, show_progress=False):
            return [
                {
                    **self.predict(folder, title),
                    'folder_path': folder,
                    'title': title,
                    'status': 'success',
                }
                for folder, title in video_list
            ]

    monkeypatch.setattr(api, 'get_predictor', lambda: DummyStandalonePredictor())
    headers = {'X-API-Key': 'standalone-secret'}

    with TestClient(api.app) as client:
        assert client.get('/model').status_code == 401
        model_res = client.get('/model', headers=headers)
        assert model_res.status_code == 200
        assert model_res.json() == {
            'model_version': 3,
            'decision_threshold': 0.61,
            'temperature': 1.42,
            'calibration_bias': -0.33,
        }

        pred_res = client.post('/predict', json={'folder_path': 'demo', 'title': 't'}, headers=headers)
        assert pred_res.status_code == 200
        assert pred_res.json()['temperature'] == 1.42
        assert pred_res.json()['calibration_bias'] == -0.33

        batch_res = client.post(
            '/predict/batch',
            json={'items': [{'folder_path': 'demo', 'title': 't'}]},
            headers=headers,
        )
        assert batch_res.status_code == 200
        assert batch_res.json()['results'][0]['temperature'] == 1.42
        assert batch_res.json()['results'][0]['calibration_bias'] == -0.33
