"""
========================================
多模态分类器模块
========================================

融合图像和文本特征，进行二分类预测
"""

import math
import torch
import torch.nn as nn
from .image_encoder import ImageEncoder
from .text_encoder import TextEncoder


class MultiModalClassifier(nn.Module):
    """
    多模态分类器

    融合图像和文本特征，进行二分类预测。
    始终对双模态特征做独立 LayerNorm，并在训练阶段应用防单模态坍塌的模态 Dropout。
    """

    def __init__(self, config, bert_model=None):
        super().__init__()
        self.config = config

        self.image_encoder = ImageEncoder(config)
        self.text_encoder = TextEncoder(config, bert_model=bert_model)

        self.image_norm = nn.LayerNorm(config.HIDDEN_DIM)
        self.text_norm = nn.LayerNorm(config.HIDDEN_DIM)

        self.image_modality_drop_prob = float(getattr(config, 'IMAGE_MODALITY_DROP_PROB', 0.05))
        self.text_modality_drop_prob = float(getattr(config, 'TEXT_MODALITY_DROP_PROB', 0.20))

        self.fusion = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM * 2, config.HIDDEN_DIM),
            nn.LayerNorm(config.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT_RATE),
        )
        self.classifier = nn.Linear(config.HIDDEN_DIM, 1)

    def init_bias_from_prior(self, positive_rate: float) -> float:
        """按训练集正类先验概率初始化分类头偏置 logit。"""
        p = min(max(float(positive_rate), 1e-4), 1.0 - 1e-4)
        prior_logit = math.log(p / (1.0 - p))
        with torch.no_grad():
            self.classifier.bias.fill_(prior_logit)
        return prior_logit

    @torch.no_grad()
    def extract_frozen_embeddings(self, images, num_images, input_ids, attention_mask):
        """提取冻结主干拼接特征 [B, IMAGE_FEATURE_DIM + TEXT_FEATURE_DIM]，用于 OOF 噪声过滤等离线分析。"""
        was_training = self.training
        if was_training:
            self.eval()
        try:
            img_feat = self.image_encoder.extract_mean_features(images, num_images)
            txt_feat = self.text_encoder.extract_pooled_features(input_ids, attention_mask)
            return torch.cat([img_feat, txt_feat], dim=1)
        finally:
            if was_training:
                self.train(True)

    def parameter_summary(self) -> dict:
        """统计总参数量、可训练参数量与冻结参数量。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            'total': total,
            'trainable': trainable,
            'frozen': total - trainable,
        }

    def _apply_modality_dropout(self, image_features, text_features):
        """训练期随机按样本置零单一模态特征，绝不同时丢弃双模态，并按保留概率缩放以保持期望幅度。"""
        if not self.training:
            return image_features, text_features

        p_img = min(max(self.image_modality_drop_prob, 0.0), 1.0)
        p_txt = min(max(self.text_modality_drop_prob, 0.0), 1.0)
        if p_img <= 0.0 and p_txt <= 0.0:
            return image_features, text_features

        batch_size = image_features.size(0)
        device = image_features.device

        if p_img > 0.0:
            drop_img = torch.rand(batch_size, device=device) < p_img
        else:
            drop_img = torch.zeros(batch_size, dtype=torch.bool, device=device)

        if p_txt > 0.0:
            drop_txt = torch.rand(batch_size, device=device) < p_txt
        else:
            drop_txt = torch.zeros(batch_size, dtype=torch.bool, device=device)

        # 若两模态同时命中丢弃，则保留图像模态
        drop_img = drop_img & (~drop_txt)

        keep_img = (~drop_img).unsqueeze(-1).to(dtype=image_features.dtype)
        keep_txt = (~drop_txt).unsqueeze(-1).to(dtype=text_features.dtype)

        eff_img_keep_prob = 1.0 - p_img * (1.0 - p_txt)
        eff_txt_keep_prob = 1.0 - p_txt

        if eff_img_keep_prob > 0.0:
            image_features = image_features * (keep_img / eff_img_keep_prob)
        else:
            image_features = image_features * keep_img

        if eff_txt_keep_prob > 0.0:
            text_features = text_features * (keep_txt / eff_txt_keep_prob)
        else:
            text_features = text_features * keep_txt

        return image_features, text_features

    def forward(self, images, num_images, input_ids, attention_mask):
        """
        前向传播

        Args:
            images: 图像张量 [batch_size, MAX_IMAGES, 3, H, W]
            num_images: 实际图片数量 [batch_size]
            input_ids: BERT输入ID [batch_size, MAX_TEXT_LENGTH]
            attention_mask: 注意力掩码 [batch_size, MAX_TEXT_LENGTH]

        Returns:
            分类logits [batch_size, 1]
        """
        image_features = self.image_norm(self.image_encoder(images, num_images))
        text_features = self.text_norm(self.text_encoder(input_ids, attention_mask))

        image_features, text_features = self._apply_modality_dropout(image_features, text_features)

        combined_features = torch.cat([image_features, text_features], dim=1)
        fused = self.fusion(combined_features)
        return self.classifier(fused)
