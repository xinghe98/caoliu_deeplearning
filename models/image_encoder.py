"""
========================================
图像编码器模块
========================================

使用预训练ResNet50提取图像特征，通过注意力机制融合多张缩略图
"""

import torch
import torch.nn as nn
from torchvision import models


class ImageEncoder(nn.Module):
    """
    图像编码器

    使用预训练的ResNet50提取图像特征，并通过注意力机制融合多张缩略图的特征。
    仅对有效图像执行前向提取，避免零填充槽污染特征与BatchNorm统计。
    """

    def __init__(self, config):
        super().__init__()
        self.config = config

        weights_spec = getattr(config, 'RESNET_WEIGHTS', 'IMAGENET1K_V2')
        if weights_spec is None:
            weights = None
        elif isinstance(weights_spec, str):
            weights = getattr(models.ResNet50_Weights, weights_spec)
        else:
            weights = weights_spec

        resnet = models.resnet50(weights=weights)

        for param in resnet.parameters():
            param.requires_grad = False

        self.backbone = nn.Sequential(*list(resnet.children())[:-1])
        self.freeze_backbone_bn = bool(getattr(config, 'FREEZE_BACKBONE_BN', True))
        self._trainable_blocks = 0

        attention_dim = int(getattr(config, 'ATTENTION_DIM', 64))
        self.attention = nn.Sequential(
            nn.LayerNorm(config.IMAGE_FEATURE_DIM),
            nn.Dropout(config.DROPOUT_RATE),
            nn.Linear(config.IMAGE_FEATURE_DIM, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1),
        )

        self.projection = nn.Sequential(
            nn.LayerNorm(config.IMAGE_FEATURE_DIM),
            nn.Dropout(config.DROPOUT_RATE),
            nn.Linear(config.IMAGE_FEATURE_DIM, config.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT_RATE),
        )

        self.set_trainable_blocks(int(getattr(config, 'UNFREEZE_IMAGE_BLOCKS', 0)))

    def _apply_freeze_eval_mode(self):
        """确保冻结主干层以及（按配置）所有主干 BatchNorm2d 始终处于 eval 模式。"""
        # conv1..layer3 (indices 0..6) 始终保持 eval
        for idx in range(7):
            self.backbone[idx].eval()

        # layer4 (index 7) 中未解冻的 bottleneck 保持 eval
        layer4 = self.backbone[7]
        frozen_cutoff = len(layer4) - self._trainable_blocks
        for idx in range(frozen_cutoff):
            layer4[idx].eval()

        # 冻结整个 backbone 内的所有 BatchNorm2d 统计量
        if self.freeze_backbone_bn:
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._apply_freeze_eval_mode()
        return self

    def set_trainable_blocks(self, num_blocks: int):
        """按块解冻 layer4 末尾的 Bottleneck 块（0=全冻结）。"""
        for param in self.backbone.parameters():
            param.requires_grad = False

        layer4 = self.backbone[7]
        num_layer4_blocks = len(layer4)
        clamped = max(0, min(int(num_blocks), num_layer4_blocks))

        if clamped > 0:
            for block in layer4[num_layer4_blocks - clamped:]:
                for param in block.parameters():
                    param.requires_grad = True

        self._trainable_blocks = clamped
        if self.training:
            self.backbone.train(True)
        self._apply_freeze_eval_mode()

    def set_layer4_trainable(self, enabled: bool):
        """在 warmup 和微调阶段之间按配置切换 ResNet layer4 可训练块。"""
        target_blocks = int(getattr(self.config, 'UNFREEZE_IMAGE_BLOCKS', 0)) if enabled else 0
        self.set_trainable_blocks(target_blocks)

    def extract_backbone_features(self, images, num_images):
        """
        仅对有效图像槽位运行 ResNet50 backbone，零填充槽位不进入主干。

        Args:
            images: 图像张量 [B, M, C, H, W]
            num_images: 每个样本的有效图片数量（list[int] 或 Tensor[B]）

        Returns:
            features: [B, M, IMAGE_FEATURE_DIM]
            valid_mask: [B, M] bool
        """
        batch_size, max_images = images.shape[:2]

        if torch.is_tensor(num_images):
            lengths = num_images.to(device=images.device, dtype=torch.long)
        else:
            lengths = torch.tensor(num_images, device=images.device, dtype=torch.long)
        lengths = lengths.clamp(min=0, max=max_images)

        positions = torch.arange(max_images, device=images.device).unsqueeze(0)
        valid_mask = positions < lengths.unsqueeze(1)

        if valid_mask.any():
            valid_features = self.backbone(images[valid_mask]).flatten(1)
            features = torch.zeros(
                batch_size,
                max_images,
                valid_features.shape[-1],
                device=valid_features.device,
                dtype=valid_features.dtype,
            )
            features = features.masked_scatter(
                valid_mask.unsqueeze(-1).expand_as(features),
                valid_features,
            )
        else:
            features = torch.zeros(
                batch_size,
                max_images,
                self.config.IMAGE_FEATURE_DIM,
                device=images.device,
                dtype=images.dtype,
            )

        return features, valid_mask

    def extract_mean_features(self, images, num_images):
        """提取按有效图像数量平均池化后的主干特征 [B, IMAGE_FEATURE_DIM]。"""
        features, valid_mask = self.extract_backbone_features(images, num_images)
        mask = valid_mask.unsqueeze(-1).to(dtype=features.dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return (features * mask).sum(dim=1) / denom

    def forward(self, images, num_images):
        """
        前向传播

        Args:
            images: 图像张量 [batch_size, MAX_IMAGES, 3, H, W]
            num_images: 每个样本的实际图片数量 [batch_size]

        Returns:
            融合后的图像特征 [batch_size, HIDDEN_DIM]
        """
        features, valid_mask = self.extract_backbone_features(images, num_images)

        attention_logits = self.attention(features)  # [B, M, 1]
        valid_mask_3d = valid_mask.unsqueeze(-1)
        has_valid = valid_mask.any(dim=1, keepdim=True).unsqueeze(-1)

        # 对存在有效图的样本将无效槽设为 -inf；全无效行保持有限 0.0 再乘 mask=0，避免反向传播产生 NaN 梯度
        masked_logits = torch.where(
            valid_mask_3d,
            attention_logits,
            torch.where(
                has_valid,
                torch.full_like(attention_logits, float('-inf')),
                torch.zeros_like(attention_logits),
            ),
        )
        attention_weights = torch.softmax(masked_logits, dim=1)
        attention_weights = attention_weights * valid_mask_3d.to(dtype=attention_weights.dtype)

        pooled_features = (features * attention_weights.to(dtype=features.dtype)).sum(dim=1)
        return self.projection(pooled_features)
