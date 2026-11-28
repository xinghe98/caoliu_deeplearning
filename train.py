"""Train a calibrated, noise-resistant multimodal attractiveness classifier.

The workflow keeps configured external folders out of model selection, filters
suspected mislabeled training samples via out-of-fold Confident Learning plus
in-training per-class loss trimming, and selects checkpoints by validation loss.
"""

import argparse
import hashlib
import json
import math
import os
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import BertTokenizer

from config import Config, get_device
from dataset import VideoDataset, load_dataset, split_train_validation
from models import MultiModalClassifier
from utils import (
    DynamicLossTracker,
    LabelSmoothingBCELoss,
    apply_calibration,
    binary_metrics,
    detect_label_noise_oof,
    fit_calibration,
    plot_training_history,
    select_threshold,
    set_seed,
    train_one_epoch,
    validate,
)

warnings.filterwarnings('ignore')

_INTERNAL_MANIFEST_COLUMNS = ('_valid_image_paths', '_sample_weight', '_sample_idx')


def parse_args():
    parser = argparse.ArgumentParser(description='视频吸引力预测模型训练')
    parser.add_argument('--resume', action='store_true', help='从 v3 checkpoint 继续训练')
    parser.add_argument('--epochs', type=int, default=None, help='覆盖总训练轮数')
    parser.add_argument('--batch-size', type=int, default=None, help='覆盖批次大小')
    parser.add_argument('--unfreeze-image-blocks', type=int, default=None, help='覆盖 ResNet layer4 解冻块数 (0-3)')
    parser.add_argument('--unfreeze-bert-layers', type=int, default=None, help='覆盖 BERT 顶层解冻层数 (0-12)')
    parser.add_argument('--no-noise-filter', action='store_true', help='禁用 OOF 脏标签过滤与训练期动态高损剔除')
    parser.add_argument('--package', type=str, default=None, help='平台训练 ZIP 或解压目录')
    parser.add_argument('--split-manifest', type=str, default=None, help='固定 split manifest CSV')
    parser.add_argument('--output-dir', type=str, default=None, help='产物输出目录')
    parser.add_argument('--run-id', type=str, default=None, help='训练 run id，写入报告')
    return parser.parse_args()


def config_snapshot(config):
    snapshot = {}
    for name in dir(config):
        if not name.isupper():
            continue
        value = getattr(config, name)
        if isinstance(value, (int, float, str, bool, list, dict)) or value is None:
            snapshot[name] = value
    return snapshot


def data_manifest_hash(dataframe):
    columns = [
        column
        for column in ('dataset_folder', 'video_id', 'title', 'download_link', 'label', '_group_id')
        if column in dataframe
    ]
    payload = dataframe[columns].fillna('').astype(str).sort_values(columns).to_csv(index=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _is_no_decay_param(name: str, parameter: torch.Tensor) -> bool:
    if parameter.ndim <= 1:
        return True
    lower = name.lower()
    return lower.endswith('.bias') or 'norm' in lower or '.bn' in lower


def make_optimizer(model, config):
    head_decay, head_no_decay = [], []
    backbone_decay, backbone_no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_backbone = name.startswith('image_encoder.backbone') or name.startswith('text_encoder.bert')
        no_decay = _is_no_decay_param(name, parameter)
        if is_backbone:
            (backbone_no_decay if no_decay else backbone_decay).append(parameter)
        else:
            (head_no_decay if no_decay else head_decay).append(parameter)

    groups = []
    if head_decay:
        groups.append({'params': head_decay, 'lr': float(config.LEARNING_RATE), 'weight_decay': float(config.WEIGHT_DECAY)})
    if head_no_decay:
        groups.append({'params': head_no_decay, 'lr': float(config.LEARNING_RATE), 'weight_decay': 0.0})
    if backbone_decay:
        groups.append({'params': backbone_decay, 'lr': float(config.BACKBONE_LEARNING_RATE), 'weight_decay': float(config.WEIGHT_DECAY)})
    if backbone_no_decay:
        groups.append({'params': backbone_no_decay, 'lr': float(config.BACKBONE_LEARNING_RATE), 'weight_decay': 0.0})
    if not groups:
        raise RuntimeError('模型没有任何可训练参数')
    return optim.AdamW(groups)


def make_scheduler(optimizer, total_epochs: int, warmup_epochs: int, min_lr_ratio: float = 0.02):
    """Epoch-level linear warmup (0.2 -> 1.0) followed by cosine decay to min_lr_ratio."""
    total_epochs = max(int(total_epochs), 1)
    warmup = max(0, min(int(warmup_epochs), max(0, total_epochs - 1)))
    min_ratio = float(min_lr_ratio)

    def lr_lambda(epoch_idx: int) -> float:
        if warmup > 0 and epoch_idx < warmup:
            return 0.2 + 0.8 * (epoch_idx + 1) / warmup
        decay_steps = max(1, total_epochs - warmup)
        progress = min(max(epoch_idx - warmup, 0) / decay_steps, 1.0)
        cosine = 0.5 * (1.0 + float(np.cos(np.pi * progress)))
        return min_ratio + (1.0 - min_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def compute_training_pos_weight(labels, config) -> float:
    """Compute moderate positive class weight (neg/pos)^power to prevent under-predicting minority positives."""
    power = float(getattr(config, 'POS_WEIGHT_POWER', 0.0))
    if power <= 0.0:
        return 1.0
    arr = np.asarray(labels, dtype=int)
    pos = int((arr == 1).sum())
    neg = int((arr == 0).sum())
    if pos <= 0 or neg <= 0:
        return 1.0
    max_w = float(getattr(config, 'POS_WEIGHT_MAX', 4.0))
    return float(np.clip((neg / pos) ** power, 1.0, max_w))


def compute_effective_prior(labels, pos_weight: float) -> tuple[float, float]:
    """Return effective weighted positive rate and its logit for bias init & balanced noise tracking."""
    arr = np.asarray(labels, dtype=int)
    pos = float((arr == 1).sum())
    neg = float((arr == 0).sum())
    denom = pos * float(pos_weight) + neg
    eff_rate = (pos * float(pos_weight)) / denom if denom > 0 else 0.5
    eff_rate = min(max(eff_rate, 1e-4), 1.0 - 1e-4)
    return eff_rate, float(math.log(eff_rate / (1.0 - eff_rate)))


def set_finetuning_stage(model, enabled: bool):
    model.image_encoder.set_layer4_trainable(enabled)
    model.text_encoder.set_last_layers_trainable(enabled)


def extract_dataset_embeddings(model, dataloader, device) -> np.ndarray:
    """Extract frozen multimodal embeddings [N, D] without updating any stats."""
    chunks = []
    model.eval()
    with torch.no_grad():
        for batch in dataloader:
            images = batch['images'].to(device)
            num_images = batch['num_images']
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            emb = model.extract_frozen_embeddings(images, num_images, input_ids, attention_mask)
            chunks.append(emb.cpu().numpy())
    if not chunks:
        return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(chunks, axis=0)


def run_oof_noise_filtering(model, train_df, config, tokenizer, device, output_dir, package_mode=False):
    """Detect and exclude/downweight suspected mislabeled samples strictly within train_df."""
    if not getattr(config, 'ENABLE_OOF_NOISE_FILTER', True):
        cleaned = train_df.copy().reset_index(drop=True)
        cleaned['_sample_weight'] = 1.0
        cleaned['_sample_idx'] = np.arange(len(cleaned), dtype=int)
        return cleaned, {'applied': False, 'reason': 'disabled_by_config', 'total': int(len(cleaned)), 'excluded': 0, 'downweighted': 0}

    probe_dataset = VideoDataset(train_df, config, tokenizer, is_training=False, package_mode=package_mode)
    probe_loader = DataLoader(probe_dataset, batch_size=config.BATCH_SIZE, shuffle=False)
    embeddings = extract_dataset_embeddings(model, probe_loader, device)

    labels = train_df['label'].to_numpy(dtype=int)
    if '_group_id' in train_df.columns:
        groups = train_df['_group_id'].astype(str).to_numpy()
    else:
        groups = np.arange(len(train_df)).astype(str)

    result = detect_label_noise_oof(
        embeddings,
        labels,
        groups,
        n_splits=int(getattr(config, 'NOISE_CV_FOLDS', 5)),
        min_samples=int(getattr(config, 'NOISE_MIN_SAMPLES', 60)),
        min_oof_roc_auc=float(getattr(config, 'NOISE_MIN_OOF_ROC_AUC', 0.60)),
        prune_self_confidence=float(getattr(config, 'NOISE_PRUNE_SELF_CONFIDENCE', 0.20)),
        downweight_self_confidence=float(getattr(config, 'NOISE_DOWNWEIGHT_SELF_CONFIDENCE', 0.35)),
        min_sample_weight=float(getattr(config, 'NOISE_MIN_SAMPLE_WEIGHT', 0.30)),
        max_prune_fraction=float(getattr(config, 'NOISE_MAX_PRUNE_FRACTION', 0.15)),
        random_state=int(getattr(config, 'RANDOM_SEED', 42)),
    )

    audit_df = pd.DataFrame({
        'dataset_folder': train_df.get('dataset_folder', pd.Series('', index=train_df.index)),
        'video_id': train_df.get('video_id', pd.Series('', index=train_df.index)),
        'title': train_df.get('title', pd.Series('', index=train_df.index)),
        'given_label': labels,
        'oof_prob_balanced': result['balanced_oof_prob'],
        'self_confidence': result['self_confidence'],
        'sample_weight': result['sample_weights'],
        'action': result['actions'],
    })
    suspects = audit_df[audit_df['action'] != 'kept'].sort_values('self_confidence', ascending=True)
    suspects.to_csv(
        os.path.join(output_dir, 'suspected_label_errors.csv'),
        index=False,
        encoding='utf-8-sig',
    )

    keep_mask = result['keep_mask']
    cleaned = train_df.loc[keep_mask].copy().reset_index(drop=True)
    cleaned['_sample_weight'] = result['sample_weights'][keep_mask].astype(float)
    cleaned['_sample_idx'] = np.arange(len(cleaned), dtype=int)

    summary = {
        'applied': bool(result['applied']),
        'reason': str(result['reason']),
        'oof_roc_auc': None if result['oof_roc_auc'] is None else float(result['oof_roc_auc']),
        **{k: int(v) for k, v in result['summary'].items()},
    }
    if summary['applied']:
        print(
            f"✓ OOF 脏标签过滤完成 (OOF ROC-AUC={summary['oof_roc_auc']:.4f}) | "
            f"剔除={summary['excluded']} (正:{summary['excluded_pos']}, 负:{summary['excluded_neg']}), "
            f"降权={summary['downweighted']}, 保留={len(cleaned)}/{summary['total']}"
        )
    else:
        print(f"⚠ 跳过 OOF 脏标签剔除: {summary['reason']}")
    return cleaned, summary


def evaluate(model, loader, criterion, device, target_precision, minimum_threshold=0.0, config=None):
    val_loss, _, _, labels, _, video_ids, titles, folders, logits = validate(model, loader, criterion, device)
    cal_kwargs = {}
    if config is not None:
        cal_kwargs = {
            'min_temp': float(getattr(config, 'CALIBRATION_MIN_TEMP', 0.25)),
            'max_temp': float(getattr(config, 'CALIBRATION_MAX_TEMP', 5.0)),
            'max_bias': float(getattr(config, 'CALIBRATION_MAX_BIAS', 3.0)),
            'l2_reg': float(getattr(config, 'CALIBRATION_L2_REG', 1e-2)),
        }
    temperature, calibration_bias = fit_calibration(logits, labels, **cal_kwargs)
    probabilities = apply_calibration(logits, temperature, calibration_bias)
    selected_threshold, threshold_info = select_threshold(labels, probabilities, target_precision)
    threshold = max(float(selected_threshold), float(minimum_threshold))
    threshold_info = {
        **threshold_info,
        'selected_threshold': float(selected_threshold),
        'minimum_threshold': float(minimum_threshold),
        'final_threshold': threshold,
        'floor_applied': threshold > float(selected_threshold),
    }
    metrics = binary_metrics(labels, probabilities, threshold)
    metrics['loss'] = float(val_loss)
    metrics['temperature'] = float(temperature)
    metrics['calibration_bias'] = float(calibration_bias)
    metrics['threshold_selection'] = threshold_info
    samples = pd.DataFrame({
        'dataset_folder': folders,
        'video_id': video_ids,
        'title': titles,
        'true_label': labels.astype(int),
        'logit': logits,
        'probability': probabilities,
        'prediction': (probabilities >= threshold).astype(int),
    })
    return metrics, samples


def write_prediction_artifacts(samples, output_dir, prefix, threshold):
    """Write all predictions plus a focused false-positive/false-negative set."""
    samples = samples.copy()
    samples['decision_threshold'] = float(threshold)
    samples.to_csv(
        os.path.join(output_dir, f'{prefix}_predictions.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    errors = samples[samples['prediction'] != samples['true_label']].copy()
    errors['error_type'] = np.where(
        errors['prediction'].eq(1), 'false_positive', 'false_negative'
    )
    errors = errors.sort_values('probability', ascending=False)
    errors.to_csv(
        os.path.join(output_dir, f'{prefix}_error_cases.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    return int(len(errors))


def write_dynamic_high_loss_report(train_df, loss_tracker, config, output_dir):
    if loss_tracker is None:
        return 0
    min_loss = float(getattr(config, 'DYNAMIC_TRIM_MIN_LOSS', 1.05))
    records = loss_tracker.get_high_loss_summary(min_loss=min_loss)
    rows = []
    for item in records:
        idx = item['sample_idx']
        if 0 <= idx < len(train_df):
            row = train_df.iloc[idx]
            rows.append({
                'sample_idx': idx,
                'dataset_folder': row.get('dataset_folder', ''),
                'video_id': row.get('video_id', ''),
                'title': row.get('title', ''),
                'given_label': item['label'],
                'ema_loss': item['ema_loss'],
                'seen_epochs': item['seen_epochs'],
            })
    pd.DataFrame(rows).to_csv(
        os.path.join(output_dir, 'dynamic_high_loss_samples.csv'),
        index=False,
        encoding='utf-8-sig',
    )
    return len(rows)


def main():
    args = parse_args()
    config = Config()
    if args.epochs is not None:
        config.NUM_EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.unfreeze_image_blocks is not None:
        config.UNFREEZE_IMAGE_BLOCKS = args.unfreeze_image_blocks
    if args.unfreeze_bert_layers is not None:
        config.UNFREEZE_BERT_LAYERS = args.unfreeze_bert_layers
    if args.no_noise_filter:
        config.ENABLE_OOF_NOISE_FILTER = False
        config.ENABLE_DYNAMIC_NOISE_TRIM = False

    set_seed(config.RANDOM_SEED)
    device = get_device()
    output_dir = args.output_dir or config.DATA_DIR
    os.makedirs(output_dir, exist_ok=True)

    package = None
    if args.package:
        from dataset import load_training_package
        package = load_training_package(args.package, split_manifest=args.split_manifest)
        package_df = package.dataframe
        train_df = package_df[package_df['split'] == 'train'].copy().reset_index(drop=True)
        val_df = package_df[package_df['split'] == 'validation'].copy().reset_index(drop=True)
        external_df = package_df[package_df['split'] == 'external_test'].copy().reset_index(drop=True)
        shadow_df = package_df[package_df['split'] == 'production_shadow_test'].copy().reset_index(drop=True)
        if len(train_df) == 0 or len(val_df) == 0:
            raise ValueError('训练包必须包含 train 与 validation 样本')
        if train_df['label'].nunique() < 2:
            raise ValueError('训练集必须同时包含正、负样本')
        print(
            f'训练包模式 run_id={args.run_id or "-"} | 训练:{len(train_df)} 验证:{len(val_df)} '
            f'影子测试:{len(shadow_df)} 外部测试:{len(external_df)}'
        )
        manifest = package_df.copy()
        manifest_hash = data_manifest_hash(manifest)
        manifest.drop(columns=list(_INTERNAL_MANIFEST_COLUMNS), errors='ignore').to_csv(
            os.path.join(output_dir, 'split_manifest.csv'), index=False, encoding='utf-8-sig'
        )
        package_mode = True
    else:
        df = load_dataset(config)
        external_folders = set(config.EXTERNAL_TEST_FOLDERS)
        external_df = df[df['dataset_folder'].isin(external_folders)].copy().reset_index(drop=True)
        development_df = df[~df['dataset_folder'].isin(external_folders)].copy().reset_index(drop=True)
        if len(external_df) and external_df['label'].nunique() < 2:
            raise ValueError('外部测试集必须同时包含正、负样本')
        train_df, val_df = split_train_validation(
            development_df, config.VALIDATION_FRACTION, config.RANDOM_SEED
        )
        print(f'训练集: {len(train_df)} | 验证集: {len(val_df)} | 锁定外部测试集: {len(external_df)}')
        manifest = pd.concat([
            train_df.assign(split='train'), val_df.assign(split='validation'),
            external_df.assign(split='external_test'),
        ], ignore_index=True)
        manifest_hash = data_manifest_hash(manifest)
        manifest.drop(columns=list(_INTERNAL_MANIFEST_COLUMNS), errors='ignore').to_csv(
            os.path.join(output_dir, 'split_manifest.csv'), index=False, encoding='utf-8-sig'
        )
        package_mode = False

    try:
        tokenizer = BertTokenizer.from_pretrained(config.BERT_MODEL_NAME)
        model = MultiModalClassifier(config).to(device)
        will_unfreeze_backbone = (
            int(getattr(config, 'UNFREEZE_IMAGE_BLOCKS', 0)) > 0
            or int(getattr(config, 'UNFREEZE_BERT_LAYERS', 0)) > 0
        )

        checkpoint_path = os.path.join(output_dir, config.MODEL_SAVE_PATH)
        start_epoch = 0
        best_val_log_loss = float('inf')
        best_val_pr_auc = -float('inf')
        patience = 0
        history = {
            'train_loss': [],
            'train_accuracy': [],
            'validation_loss': [],
            'validation_log_loss': [],
            'validation_pr_auc': [],
            'validation_roc_auc': [],
            'validation_uncertain_40_60': [],
            'validation_prob_separation': [],
            'temperature': [],
            'calibration_bias': [],
            'learning_rate': [],
            'dynamic_trimmed_count': [],
        }

        if args.resume:
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if int(checkpoint.get('format_version', 1)) < 3 or 'model_config' not in checkpoint:
                raise ValueError('仅支持从 v3 新版 checkpoint 续训，请直接从头训练新版模型。')
            model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = int(checkpoint['epoch']) + 1
            ckpt_metrics = checkpoint.get('metrics', {})
            best_val_log_loss = float(ckpt_metrics.get('log_loss', ckpt_metrics.get('loss', float('inf'))))
            best_val_pr_auc = float(ckpt_metrics.get('pr_auc', -float('inf')))
            history = checkpoint.get('history', history)
            history.setdefault('validation_uncertain_40_60', [])
            history.setdefault('validation_prob_separation', [])
            noise_summary = checkpoint.get('noise_filter_summary', {'applied': False, 'reason': 'resumed'})
            train_df = train_df.copy().reset_index(drop=True)
            train_df['_sample_weight'] = 1.0
            train_df['_sample_idx'] = np.arange(len(train_df), dtype=int)
            pos_weight_val = compute_training_pos_weight(train_df['label'], config)
            _, effective_prior_logit = compute_effective_prior(train_df['label'], pos_weight_val)
            print(f'从 epoch {start_epoch + 1} 继续训练，当前最佳校准 NLL: {best_val_log_loss:.4f}')
        else:
            train_df, noise_summary = run_oof_noise_filtering(
                model, train_df, config, tokenizer, device, output_dir, package_mode=package_mode
            )
            pos_weight_val = compute_training_pos_weight(train_df['label'], config)
            eff_rate, effective_prior_logit = compute_effective_prior(train_df['label'], pos_weight_val)
            if getattr(config, 'INIT_CLASSIFIER_BIAS_FROM_PRIOR', True) and len(train_df) > 0:
                prior_logit = model.init_bias_from_prior(eff_rate)
                print(
                    f"✓ 分类头偏置按加权先验初始化: raw_pos={train_df['label'].mean():.2%}, "
                    f"pos_weight={pos_weight_val:.2f}, eff_pos={eff_rate:.2%}, bias={prior_logit:.3f}"
                )

        param_stats = model.parameter_summary()
        print(
            f"✓ 模型参数统计: 总计={param_stats['total']:,} | "
            f"当前可训练={param_stats['trainable']:,} | 冻结={param_stats['frozen']:,}"
        )

        train_loader = DataLoader(
            VideoDataset(train_df, config, tokenizer, is_training=True, package_mode=package_mode),
            batch_size=config.BATCH_SIZE,
            shuffle=True,
        )
        val_loader = DataLoader(
            VideoDataset(val_df, config, tokenizer, is_training=False, package_mode=package_mode),
            batch_size=config.BATCH_SIZE,
            shuffle=False,
        )
        external_loader = None
        if len(external_df):
            external_loader = DataLoader(
                VideoDataset(external_df, config, tokenizer, is_training=False, package_mode=package_mode),
                batch_size=config.BATCH_SIZE,
                shuffle=False,
            )

        pos_weight_tensor = (
            torch.tensor([pos_weight_val], dtype=torch.float32, device=device)
            if pos_weight_val > 1.0 + 1e-6
            else None
        )
        train_criterion = LabelSmoothingBCELoss(
            smoothing=float(getattr(config, 'LABEL_SMOOTHING', 0.02)),
            pos_weight=pos_weight_tensor,
            reduction='none',
        )
        val_criterion = nn.BCEWithLogitsLoss()
        loss_tracker = (
            DynamicLossTracker(ema_alpha=float(getattr(config, 'DYNAMIC_LOSS_EMA_ALPHA', 0.6)))
            if getattr(config, 'ENABLE_DYNAMIC_NOISE_TRIM', True)
            else None
        )
        min_early_stop_epoch = int(getattr(config, 'MIN_EARLY_STOP_EPOCH', 6))

        optimizer = None
        scheduler = None
        for epoch in range(start_epoch, config.NUM_EPOCHS):
            if will_unfreeze_backbone:
                finetune = epoch >= config.WARMUP_EPOCHS
                set_finetuning_stage(model, finetune)
                if optimizer is None or (epoch == config.WARMUP_EPOCHS and start_epoch <= config.WARMUP_EPOCHS):
                    optimizer = make_optimizer(model, config)
                    remaining = config.NUM_EPOCHS - epoch
                    stage_warmup = config.WARMUP_EPOCHS if not finetune else min(2, remaining)
                    scheduler = make_scheduler(optimizer, remaining, stage_warmup, config.MIN_LR_RATIO)
                    if finetune:
                        patience = 0  # 解冻微调新阶段重置早停计数
                    stage = '主干轻量微调' if finetune else '分类头预热'
                    stats = model.parameter_summary()
                    print(f"\nEpoch {epoch + 1}/{config.NUM_EPOCHS} — {stage} (可训练参数: {stats['trainable']:,})")
            elif optimizer is None:
                set_finetuning_stage(model, False)
                optimizer = make_optimizer(model, config)
                scheduler = make_scheduler(
                    optimizer,
                    max(1, config.NUM_EPOCHS - start_epoch),
                    config.WARMUP_EPOCHS,
                    config.MIN_LR_RATIO,
                )
                print(f"\nEpoch {epoch + 1}/{config.NUM_EPOCHS} — 冻结主干训练分类头")

            dynamic_weights = (
                loss_tracker.compute_dynamic_weights(
                    epoch,
                    start_epoch=int(getattr(config, 'DYNAMIC_TRIM_START_EPOCH', 4)),
                    trim_fraction=float(getattr(config, 'DYNAMIC_TRIM_FRACTION', 0.04)),
                    min_loss=float(getattr(config, 'DYNAMIC_TRIM_MIN_LOSS', 1.60)),
                )
                if loss_tracker is not None
                else None
            )
            trimmed_count = len(dynamic_weights) if dynamic_weights else 0
            current_lr = float(optimizer.param_groups[0]['lr'])

            train_loss, train_accuracy = train_one_epoch(
                model,
                train_loader,
                train_criterion,
                optimizer,
                device,
                epoch,
                grad_clip_norm=float(getattr(config, 'GRAD_CLIP_NORM', 1.0)),
                dynamic_weights=dynamic_weights,
                loss_tracker=loss_tracker,
                prior_logit=effective_prior_logit,
            )
            scheduler.step()

            metrics, samples = evaluate(
                model,
                val_loader,
                val_criterion,
                device,
                config.TARGET_PRECISION,
                config.MIN_DECISION_THRESHOLD,
                config=config,
            )

            history['train_loss'].append(float(train_loss))
            history['train_accuracy'].append(float(train_accuracy))
            history['validation_loss'].append(float(metrics['loss']))
            history['validation_log_loss'].append(float(metrics['log_loss']))
            history['validation_pr_auc'].append(float(metrics['pr_auc']))
            history['validation_roc_auc'].append(float(metrics['roc_auc']))
            history['validation_uncertain_40_60'].append(float(metrics['uncertain_rate_40_60']))
            history['validation_prob_separation'].append(
                None if metrics['prob_separation'] is None else float(metrics['prob_separation'])
            )
            history['temperature'].append(float(metrics['temperature']))
            history['calibration_bias'].append(float(metrics['calibration_bias']))
            history['learning_rate'].append(current_lr)
            history['dynamic_trimmed_count'].append(int(trimmed_count))

            sep_text = f"{metrics['prob_separation']:+.3f}" if metrics['prob_separation'] is not None else 'n/a'
            warn_tag = ' [模糊告警]' if metrics.get('blurry_warning') else ''
            print(
                f"Epoch {epoch + 1:02d}/{config.NUM_EPOCHS} | lr={current_lr:.2e} | trim={trimmed_count} | "
                f"训练 loss={train_loss:.4f}, acc={train_accuracy:.2%} | "
                f"验证 cal_nll={metrics['log_loss']:.4f}, PR-AUC={metrics['pr_auc']:.4f}, "
                f"ROC-AUC={metrics['roc_auc']:.4f}, mid40-60={metrics['uncertain_rate_40_60']:.1%}, "
                f"sep={sep_text}, max_p={metrics['prob_max']:.3f}, "
                f"T={metrics['temperature']:.2f}, b={metrics['calibration_bias']:+.2f}, "
                f"th={metrics['threshold']:.3f}{warn_tag}"
            )

            cur_cal_nll = float(metrics['log_loss'])
            cur_pr_auc = float(metrics['pr_auc']) if math.isfinite(metrics['pr_auc']) else -float('inf')
            improved = (cur_cal_nll < best_val_log_loss - 1e-4) or (
                abs(cur_cal_nll - best_val_log_loss) <= 5e-4 and cur_pr_auc > best_val_pr_auc + 1e-4
            )
            if improved:
                best_val_log_loss = min(best_val_log_loss, cur_cal_nll)
                best_val_pr_auc = max(best_val_pr_auc, cur_pr_auc)
                patience = 0
                checkpoint = {
                    'format_version': 3,
                    'epoch': int(epoch),
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'model_config': config_snapshot(config),
                    'data_manifest_hash': manifest_hash,
                    'metrics': metrics,
                    'decision_threshold': float(metrics['threshold']),
                    'temperature': float(metrics['temperature']),
                    'calibration_bias': float(metrics['calibration_bias']),
                    'noise_filter_summary': noise_summary,
                    'history': history,
                }
                torch.save(checkpoint, checkpoint_path)
                write_prediction_artifacts(samples, output_dir, 'validation', metrics['threshold'])
                print('✓ 已按校准验证 NLL 最低保存最佳模型')
            elif (epoch + 1) >= min_early_stop_epoch:
                patience += 1
                if patience >= config.EARLY_STOPPING_PATIENCE:
                    print(f'早停：校准验证 NLL 连续 {patience} 轮未改善')
                    break

        dynamic_suspect_count = write_dynamic_high_loss_report(train_df, loss_tracker, config, output_dir)

        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        report = {
            'format_version': 3,
            'validation': checkpoint['metrics'],
            'noise_filter': noise_summary,
            'pos_weight': float(pos_weight_val),
            'dynamic_high_loss_count': int(dynamic_suspect_count),
            'data_manifest_hash': manifest_hash,
            'run_id': args.run_id,
            'package_mode': package_mode,
        }
        if external_loader is not None:
            _, _, _, labels, _, video_ids, titles, folders, logits = validate(model, external_loader, val_criterion, device)
            probabilities = apply_calibration(
                logits,
                checkpoint['temperature'],
                checkpoint.get('calibration_bias', 0.0),
            )
            report['external_test'] = binary_metrics(labels, probabilities, checkpoint['decision_threshold'])
            external_samples = pd.DataFrame({
                'dataset_folder': folders,
                'video_id': video_ids,
                'title': titles,
                'true_label': labels.astype(int),
                'logit': logits,
                'probability': probabilities,
                'prediction': (probabilities >= checkpoint['decision_threshold']).astype(int),
            })
            report['external_test_error_count'] = write_prediction_artifacts(
                external_samples, output_dir, 'external_test', checkpoint['decision_threshold']
            )
            ext_m = report['external_test']
            ext_sep = f"{ext_m['prob_separation']:+.3f}" if ext_m.get('prob_separation') is not None else 'n/a'
            print(
                f"外部测试 PR-AUC={ext_m['pr_auc']:.4f}, ROC-AUC={ext_m['roc_auc']:.4f}, "
                f"precision={ext_m['precision']:.2%}, recall={ext_m['recall']:.2%}, "
                f"mid40-60={ext_m['uncertain_rate_40_60']:.1%}, sep={ext_sep}, max_p={ext_m['prob_max']:.3f}"
            )
        validation_samples = pd.read_csv(os.path.join(output_dir, 'validation_predictions.csv'), encoding='utf-8-sig')
        report['validation_error_count'] = int(
            (validation_samples['prediction'] != validation_samples['true_label']).sum()
        )
        with open(os.path.join(output_dir, 'evaluation_report.json'), 'w', encoding='utf-8') as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        with open(os.path.join(output_dir, 'training_history.json'), 'w', encoding='utf-8') as handle:
            json.dump(history, handle, ensure_ascii=False, indent=2)
        plot_training_history(
            history['train_loss'],
            history['validation_log_loss'],
            history['train_accuracy'],
            history['validation_pr_auc'],
            os.path.join(output_dir, 'training_history.png'),
            val_metric_label='Val PR-AUC',
        )
    finally:
        if package is not None:
            package.close()


if __name__ == '__main__':
    main()
