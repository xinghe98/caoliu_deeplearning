"""
========================================
训练器模块
========================================

包含训练和验证相关的函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score


def _extract_sample_indices(sample_indices):
    if torch.is_tensor(sample_indices):
        return [int(idx) for idx in sample_indices.detach().cpu().reshape(-1).tolist()]
    return [int(idx) for idx in sample_indices]


def _compute_batch_loss(criterion, logits, labels, weights):
    """Compute weighted batch loss supporting both reduction='none' and reduced criteria."""
    weight_sum = weights.sum()
    if float(weight_sum.item()) <= 0.0:
        return None

    reduction = getattr(criterion, 'reduction', 'mean')
    if reduction == 'none':
        per_sample_losses = criterion(logits, labels).reshape(-1)
        return (per_sample_losses * weights).sum() / weight_sum

    uniform_weights = bool(torch.allclose(weights, torch.ones_like(weights)))
    if uniform_weights:
        loss = criterion(logits, labels)
        return loss.mean() if loss.numel() > 1 else loss

    if isinstance(criterion, nn.BCEWithLogitsLoss):
        pos_weight = criterion.pos_weight
        if pos_weight is not None and (pos_weight.device != logits.device or pos_weight.dtype != logits.dtype):
            pos_weight = pos_weight.to(device=logits.device, dtype=logits.dtype)
        per_sample_losses = F.binary_cross_entropy_with_logits(
            logits, labels, pos_weight=pos_weight, reduction='none'
        ).reshape(-1)
        return (per_sample_losses * weights).sum() / weight_sum

    if hasattr(criterion, 'smoothing') and hasattr(criterion, 'pos_weight'):
        targets_smooth = labels * (1.0 - float(criterion.smoothing)) + 0.5 * float(criterion.smoothing)
        pos_weight = criterion.pos_weight
        if pos_weight is not None:
            if not torch.is_tensor(pos_weight):
                pos_weight = torch.as_tensor(pos_weight, dtype=logits.dtype, device=logits.device)
            elif pos_weight.device != logits.device or pos_weight.dtype != logits.dtype:
                pos_weight = pos_weight.to(device=logits.device, dtype=logits.dtype)
        per_sample_losses = F.binary_cross_entropy_with_logits(
            logits, targets_smooth, pos_weight=pos_weight, reduction='none'
        ).reshape(-1)
        return (per_sample_losses * weights).sum() / weight_sum

    loss = criterion(logits, labels)
    if loss.numel() == weights.numel():
        return (loss.reshape(-1) * weights).sum() / weight_sum
    return loss


def train_one_epoch(
    model,
    dataloader,
    criterion,
    optimizer,
    device,
    epoch,
    *,
    grad_clip_norm=1.0,
    dynamic_weights=None,
    loss_tracker=None,
    prior_logit=0.0,
):
    """
    训练一个epoch

    Args:
        model: 模型
        dataloader: 训练数据加载器
        criterion: 损失函数（支持 reduction='none' 或 'mean'）
        optimizer: 优化器
        device: 计算设备
        epoch: 当前epoch编号
        grad_clip_norm: 梯度裁剪最大范数
        dynamic_weights: 可选 dict[int, float]，按 sample_idx 覆盖样本动态权重
        loss_tracker: 可选 DynamicLossTracker，记录每样本先验平衡后的未平滑 BCE 损失
        prior_logit: 训练集有效先验 logit，用于消除类别不平衡对高损剔除的单边偏差

    Returns:
        平均损失和准确率
    """
    model.train()
    total_loss = 0.0
    active_batches = 0
    correct = 0
    total = 0

    for batch_idx, batch in enumerate(dataloader):
        # 将数据移动到设备
        images = batch['images'].to(device)
        num_images = batch['num_images']
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)

        # 清零梯度
        optimizer.zero_grad()

        # 前向传播
        logits = model(images, num_images, input_ids, attention_mask)
        labels = batch['label'].to(device).float().reshape_as(logits)
        batch_size = labels.numel()

        if 'sample_weight' in batch:
            weights = torch.as_tensor(batch['sample_weight'], dtype=torch.float32, device=device).reshape(-1)
        else:
            weights = torch.ones(batch_size, dtype=torch.float32, device=device)

        sample_indices = batch.get('sample_idx')
        if dynamic_weights is not None and sample_indices is not None:
            idx_list = _extract_sample_indices(sample_indices)
            dyn_w = torch.tensor(
                [float(dynamic_weights.get(idx, 1.0)) for idx in idx_list],
                dtype=torch.float32,
                device=device,
            )
            weights = weights * dyn_w

        if loss_tracker is not None and sample_indices is not None:
            with torch.no_grad():
                balanced_logits = logits.detach() - float(prior_logit)
                raw_per_sample_bce = F.binary_cross_entropy_with_logits(
                    balanced_logits,
                    labels.detach(),
                    reduction='none',
                ).reshape(-1)
            loss_tracker.update(sample_indices, raw_per_sample_bce, labels.detach().reshape(-1))

        # 计算加权损失
        loss = _compute_batch_loss(criterion, logits, labels, weights)
        if loss is None:
            continue

        # 反向传播
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        if grad_clip_norm is not None and float(grad_clip_norm) > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))

        # 更新参数
        optimizer.step()

        # 统计（仅统计权重 > 0 的有效样本）
        total_loss += float(loss.item())
        active_batches += 1
        active_mask = weights > 0.0
        predictions = (torch.sigmoid(logits.detach()).reshape(-1) > 0.5).float()
        targets_flat = labels.detach().reshape(-1)
        correct += int(((predictions == targets_flat) & active_mask).sum().item())
        total += int(active_mask.sum().item())

        # 打印进度
        if (batch_idx + 1) % 10 == 0 and total > 0:
            print(f"  Epoch {epoch+1} | Batch {batch_idx+1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | Acc: {correct/total*100:.2f}%")

    avg_loss = total_loss / active_batches if active_batches > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0

    return avg_loss, accuracy


def validate(model, dataloader, criterion, device):
    """
    验证模型

    Args:
        model: 模型
        dataloader: 验证数据加载器
        criterion: 损失函数
        device: 计算设备

    Returns:
        平均损失、准确率、预测结果和真实标签
    """
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_labels = []
    all_probs = []
    all_logits = []
    all_video_ids = []
    all_titles = []
    all_dataset_folders = []

    with torch.no_grad():
        for batch in dataloader:
            # 将数据移动到设备
            images = batch['images'].to(device)
            num_images = batch['num_images']
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            # 获取元数据
            video_ids = batch['video_id']
            titles = batch['title']
            dataset_folders = batch.get('dataset_folder', [''] * len(video_ids))

            # 前向传播
            logits = model(images, num_images, input_ids, attention_mask)
            labels = batch['label'].to(device).float().reshape_as(logits)

            # 计算损失
            loss = criterion(logits, labels)
            if loss.numel() > 1:
                loss = loss.mean()
            total_loss += float(loss.item())

            # 获取预测结果
            probs = torch.sigmoid(logits)
            predictions = (probs > 0.5).float()

            all_predictions.extend(predictions.cpu().numpy().flatten())
            all_labels.extend(labels.cpu().numpy().flatten())
            all_probs.extend(probs.cpu().numpy().flatten())
            all_logits.extend(logits.cpu().numpy().flatten())
            all_video_ids.extend(video_ids)
            all_titles.extend(titles)
            all_dataset_folders.extend(dataset_folders)

    avg_loss = total_loss / len(dataloader) if len(dataloader) > 0 else 0.0
    accuracy = float(accuracy_score(all_labels, all_predictions)) if len(all_labels) > 0 else 0.0

    return (avg_loss, accuracy, np.array(all_predictions), np.array(all_labels),
            np.array(all_probs), all_video_ids, all_titles, all_dataset_folders,
            np.array(all_logits))
