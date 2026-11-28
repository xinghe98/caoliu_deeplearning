"""Unit tests for v3 anti-overfitting architecture, Platt calibration, and dirty-data filtering."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertConfig

from config import Config
from dataset import VideoDataset, _is_valid_image, _list_image_files, load_dataset
from models import MultiModalClassifier
from pack_candidate import pack_candidate
from platform_app.database import SessionLocal
from platform_app.model_manager import ModelManager
from platform_app.models import ModelVersion
from tests.conftest import make_image
import train
from utils import (
    DynamicLossTracker,
    LabelSmoothingBCELoss,
    apply_calibration,
    detect_label_noise_oof,
    fit_calibration,
    train_one_epoch,
)


def _offline_config():
    cfg = Config()
    cfg.RESNET_WEIGHTS = None
    return cfg


def _tiny_bert_config():
    return BertConfig(
        vocab_size=256,
        hidden_size=768,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=512,
        max_position_embeddings=64,
    )


class _DummyTokenizer:
    cls_token_id = 101
    sep_token_id = 102
    pad_token_id = 0

    def __call__(self, text, padding='max_length', truncation=True, max_length=16, return_tensors='pt'):
        tokens = [101] + [((ord(ch) % 200) + 10) for ch in str(text)[: max_length - 2]] + [102]
        mask = [1] * len(tokens)
        while len(tokens) < max_length:
            tokens.append(0)
            mask.append(0)
        return {
            'input_ids': torch.tensor([tokens[:max_length]], dtype=torch.long),
            'attention_mask': torch.tensor([mask[:max_length]], dtype=torch.long),
        }


def test_zero_padding_isolation_and_frozen_bn_stats():
    cfg = _offline_config()
    model = MultiModalClassifier(cfg, bert_model=_tiny_bert_config())
    model.train()

    # All ResNet BatchNorm2d layers and BERT must stay in eval mode under default frozen config.
    bn_layers = [m for m in model.image_encoder.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    assert len(bn_layers) > 0
    assert all(not m.training for m in bn_layers)
    assert not model.text_encoder.bert.training

    torch.manual_seed(0)
    images_a = torch.randn(2, cfg.MAX_IMAGES_PER_VIDEO, 3, 64, 64)
    images_b = images_a.clone()
    # Corrupt padded slots with NaN / extreme values; valid slots must be unaffected.
    images_b[0, 2:] = float('nan')
    images_b[1, 1:] = 1e9
    num_images = [2, 1]
    input_ids = torch.randint(10, 200, (2, 12))
    attention_mask = torch.ones((2, 12), dtype=torch.long)

    model.eval()
    with torch.no_grad():
        out_a = model(images_a, num_images, input_ids, attention_mask)
        out_b = model(images_b, num_images, input_ids, attention_mask)
        emb_a = model.extract_frozen_embeddings(images_a, num_images, input_ids, attention_mask)
        emb_b = model.extract_frozen_embeddings(images_b, num_images, input_ids, attention_mask)
    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.allclose(emb_a, emb_b, atol=1e-6)

    # Forward + backward in train mode must never increment backbone BN tracking counters.
    model.train()
    logits = model(images_a, [2, 0], input_ids, attention_mask)
    loss = nn.BCEWithLogitsLoss()(logits, torch.tensor([[1.0], [0.0]]))
    loss.backward()
    assert torch.isfinite(loss)
    assert all(int(m.num_batches_tracked.item()) == 0 for m in bn_layers)
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()


def test_platt_calibration_avoids_50_percent_collapse_on_imbalanced_overfit_logits():
    rng = np.random.default_rng(42)
    n = 300
    labels = (rng.random(n) < 0.2).astype(int)
    # Simulate an overconfident shifted model on imbalanced data.
    logits = np.where(labels == 1, rng.normal(2.5, 1.0, n), rng.normal(-1.0, 1.5, n))

    temperature, bias = fit_calibration(logits, labels)
    probs = apply_calibration(logits, temperature, bias)

    assert 0.25 <= temperature <= 5.0
    assert -3.0 <= bias <= 3.0
    assert probs[labels == 1].mean() > 0.55
    assert probs[labels == 0].mean() < 0.25
    assert probs.std() > 0.20


def test_oof_noise_filter_prunes_mislabeled_samples_stratified():
    rng = np.random.default_rng(123)
    n = 200
    true_labels = np.array([1] * 40 + [0] * 160)
    features = rng.normal(0.0, 1.0, size=(n, 16))
    features[true_labels == 1, :4] += 2.2
    features[true_labels == 0, :4] -= 1.0

    noisy_labels = true_labels.copy()
    flipped_indices = [0, 1, 2, 40, 41, 42, 43, 44]
    noisy_labels[flipped_indices] = 1 - noisy_labels[flipped_indices]
    groups = np.array([f'g{i}' for i in range(n)])

    result = detect_label_noise_oof(
        features,
        noisy_labels,
        groups,
        n_splits=5,
        min_samples=60,
        min_oof_roc_auc=0.60,
        prune_self_confidence=0.20,
        downweight_self_confidence=0.35,
        max_prune_fraction=0.15,
        random_state=42,
    )

    assert result['applied'] is True
    assert result['oof_roc_auc'] > 0.80
    excluded_set = set(np.where(~result['keep_mask'])[0].tolist())
    assert len(excluded_set) >= 4
    # Every excluded sample in this clean-separated synthetic test should be a true label flip.
    assert excluded_set.issubset(set(flipped_indices))
    assert result['summary']['excluded_pos'] <= int(40 * 0.15)
    assert result['summary']['excluded_neg'] <= int(160 * 0.15)


def test_dynamic_loss_tracker_trims_only_persistent_high_loss_per_class():
    tracker = DynamicLossTracker(ema_alpha=0.6)
    indices = list(range(40))
    labels = [1] * 20 + [0] * 20

    for _epoch in range(4):
        losses = [0.2] * 40
        losses[0] = 3.5   # persistently noisy positive
        losses[20] = 3.2  # persistently noisy negative
        tracker.update(indices, losses, labels)

    assert tracker.compute_dynamic_weights(epoch=2, start_epoch=3, trim_fraction=0.10, min_loss=1.05) == {}
    trimmed = tracker.compute_dynamic_weights(epoch=3, start_epoch=3, trim_fraction=0.10, min_loss=1.05)
    assert trimmed == {0: 0.0, 20: 0.0}


def test_dataset_hygiene_and_end_to_end_training_step(tmp_path):
    dataset_dir = tmp_path / '数据集1'
    v1 = dataset_dir / 'video_1'
    v2 = dataset_dir / 'video_2'
    v3 = dataset_dir / 'video_3'
    make_image(v1 / 'image_01.jpg')
    make_image(v1 / 'image_02.jpg')
    (v1 / '._image_01.jpg').write_bytes(b'appledouble')
    (v1 / 'broken.jpg').write_bytes(b'not-an-image')

    make_image(v2 / 'image_01.jpg')
    v3.mkdir(parents=True)
    (v3 / 'corrupt_only.jpg').write_bytes(b'corrupt')

    assert len(_list_image_files(v1)) == 3  # ignores ._image_01.jpg
    assert _is_valid_image(v1 / 'image_01.jpg') is True
    assert _is_valid_image(v1 / 'broken.jpg') is False

    pd.DataFrame([
        {'video_id': 'video_1', 'title': '很好的测试视频标题内容', 'label': 1, 'download_link': 'link1'},
        {'video_id': 'video_2', 'title': '普通测试视频标题内容', 'label': 0, 'download_link': 'link2'},
        {'video_id': 'video_3', 'title': '全坏图样本', 'label': 1, 'download_link': 'link3'},
        {'video_id': 'video_1', 'title': '无效标签样本', 'label': 2, 'download_link': 'link4'},
    ]).to_csv(dataset_dir / 'index.csv', index=False, encoding='utf-8-sig')

    cfg = _offline_config()
    cfg.DATA_DIR = str(tmp_path)
    cfg.DATASET_FOLDERS = ['数据集1']
    cfg.MAX_TEXT_LENGTH = 16

    df = load_dataset(cfg)
    assert len(df) == 2
    assert set(df['video_id']) == {'video_1', 'video_2'}

    df['_sample_weight'] = [1.0, 0.5]
    df['_sample_idx'] = [0, 1]
    ds = VideoDataset(df, cfg, _DummyTokenizer(), is_training=True)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = MultiModalClassifier(cfg, bert_model=_tiny_bert_config())
    model.init_bias_from_prior(0.2)
    optimizer = train.make_optimizer(model, cfg)
    scheduler = train.make_scheduler(optimizer, total_epochs=5, warmup_epochs=2, min_lr_ratio=0.02)
    criterion = LabelSmoothingBCELoss(smoothing=cfg.LABEL_SMOOTHING, reduction='none')
    tracker = DynamicLossTracker(ema_alpha=0.6)

    loss, acc = train_one_epoch(
        model,
        loader,
        criterion,
        optimizer,
        torch.device('cpu'),
        epoch=0,
        grad_clip_norm=cfg.GRAD_CLIP_NORM,
        dynamic_weights={1: 0.0},
        loss_tracker=tracker,
    )
    scheduler.step()

    assert np.isfinite(loss)
    assert 0.0 <= acc <= 1.0
    assert set(tracker.ema_losses.keys()) == {0, 1}

    # Verify v3 checkpoint is loadable with weights_only=True (required by platform_app/candidates.py).
    ckpt_path = tmp_path / 'best_model.pth'
    torch.save({
        'format_version': 3,
        'epoch': 0,
        'model_state_dict': model.state_dict(),
        'model_config': train.config_snapshot(cfg),
        'decision_threshold': 0.5,
        'temperature': 1.2,
        'calibration_bias': -0.4,
        'metrics': {'loss': 0.4, 'pr_auc': 0.7, 'calibration_bias': -0.4},
        'data_manifest_hash': 'abc',
    }, ckpt_path)
    loaded = torch.load(ckpt_path, map_location='cpu', weights_only=True)
    assert loaded['format_version'] == 3
    assert loaded['calibration_bias'] == pytest.approx(-0.4)


def test_pack_candidate_and_model_manager_sync_calibration_bias(platform_env, tmp_path):
    src = tmp_path / 'run_out'
    src.mkdir()
    torch.save({
        'format_version': 3,
        'model_state_dict': {'w': torch.tensor(1.0)},
        'decision_threshold': 0.52,
        'temperature': 1.3,
        'calibration_bias': -0.65,
    }, src / 'best_model.pth')
    (src / 'evaluation_report.json').write_text(
        json.dumps({'validation': {'threshold': 0.52, 'temperature': 1.3, 'calibration_bias': -0.65}}),
        encoding='utf-8',
    )
    (src / 'suspected_label_errors.csv').write_text('video_id,action\nv1,excluded\n', encoding='utf-8-sig')
    out_zip = tmp_path / 'candidate_v3.zip'
    pack_candidate(src, out_zip, run_id='v3-run')
    with zipfile.ZipFile(out_zip) as archive:
        manifest = json.loads(archive.read('model_manifest.json'))
        assert 'suspected_label_errors.csv' in archive.namelist()
    assert manifest['calibration_bias'] == pytest.approx(-0.65)

    class _StubPredictor:
        def __init__(self, _path):
            self.decision_threshold = 0.5
            self.temperature = 1.0
            self.calibration_bias = 0.0

    with SessionLocal() as session:
        mv = ModelVersion(
            version='v3-sync',
            status='active',
            checkpoint_path=str(src / 'best_model.pth'),
            decision_threshold=0.52,
            temperature=1.3,
            metrics={'calibration_bias': -0.65},
        )
        session.add(mv)
        session.commit()
        manager = ModelManager()
        _, predictor = manager.load_active(session, predictor_factory=_StubPredictor)
        assert predictor.decision_threshold == pytest.approx(0.52)
        assert predictor.temperature == pytest.approx(1.3)
        assert predictor.calibration_bias == pytest.approx(-0.65)


def test_binary_metrics_probability_clarity_and_blurry_warning():
    from utils.evaluation import binary_metrics

    labels = np.array([0, 0, 0, 0, 1, 1])
    sharp_probs = np.array([0.05, 0.08, 0.12, 0.15, 0.78, 0.88])
    sharp = binary_metrics(labels, sharp_probs, threshold=0.5)
    assert sharp['uncertain_rate_40_60'] == pytest.approx(0.0)
    assert sharp['pos_prob_mean'] == pytest.approx(0.83)
    assert sharp['neg_prob_mean'] == pytest.approx(0.10)
    assert sharp['prob_separation'] == pytest.approx(0.73)
    assert sharp['blurry_warning'] is False

    blurry_probs = np.array([0.45, 0.48, 0.50, 0.52, 0.51, 0.54])
    blurry = binary_metrics(labels, blurry_probs, threshold=0.5)
    assert blurry['uncertain_rate_40_60'] == pytest.approx(1.0)
    assert blurry['prob_separation'] < 0.08
    assert blurry['blurry_warning'] is True

    underfit_probs = np.array([0.08, 0.10, 0.12, 0.14, 0.20, 0.25])
    underfit = binary_metrics(labels, underfit_probs, threshold=0.45)
    assert underfit['prob_max'] < 0.45
    assert underfit['blurry_warning'] is True


def test_prior_balanced_loss_tracking_and_pos_weight_helpers():
    cfg = _offline_config()
    labels = np.array([1] * 15 + [0] * 85)
    pw = train.compute_training_pos_weight(labels, cfg)
    assert pw == pytest.approx((85 / 15) ** 0.5, rel=1e-4)
    eff_rate, eff_logit = train.compute_effective_prior(labels, pw)
    assert 0.25 < eff_rate < 0.50
    assert eff_logit < 0.0

    # Prior-balanced loss tracker must treat base-rate logits symmetrically for pos and neg samples.
    class _ConstLogitModel(nn.Module):
        def __init__(self, value: float):
            super().__init__()
            self.w = nn.Parameter(torch.tensor([value], dtype=torch.float32))

        def forward(self, images, num_images, input_ids, attention_mask):
            return self.w.expand(images.size(0), 1)

    model = _ConstLogitModel(eff_logit)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)
    tracker = DynamicLossTracker(ema_alpha=1.0)
    batch = {
        'images': torch.zeros(2, 1, 3, 4, 4),
        'num_images': [1, 1],
        'input_ids': torch.zeros(2, 4, dtype=torch.long),
        'attention_mask': torch.ones(2, 4, dtype=torch.long),
        'label': torch.tensor([1.0, 0.0]),
        'sample_idx': torch.tensor([0, 1]),
        'sample_weight': torch.tensor([1.0, 1.0]),
    }
    train_one_epoch(
        model,
        [batch],
        LabelSmoothingBCELoss(smoothing=0.02, reduction='none'),
        opt,
        torch.device('cpu'),
        epoch=0,
        loss_tracker=tracker,
        prior_logit=eff_logit,
    )
    # At balanced logit = 0, both positive (idx 0) and negative (idx 1) must have identical ~ln(2) loss!
    assert tracker.ema_losses[0] == pytest.approx(tracker.ema_losses[1], abs=1e-5)
    assert tracker.ema_losses[0] == pytest.approx(0.693147, abs=1e-4)

