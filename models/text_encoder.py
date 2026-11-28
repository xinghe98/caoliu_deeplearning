"""
========================================
文本编码器模块
========================================

使用预训练BERT模型提取标题的语义特征
"""

import torch.nn as nn
from transformers import BertConfig, BertModel


class TextEncoder(nn.Module):
    """
    文本编码器

    使用预训练的BERT模型提取标题的语义特征，采用掩码平均池化以适配冻结/轻微调场景。
    """

    def __init__(self, config, bert_model=None):
        super().__init__()
        self.config = config

        if bert_model is None:
            self.bert = BertModel.from_pretrained(config.BERT_MODEL_NAME)
        elif isinstance(bert_model, BertConfig):
            self.bert = BertModel(bert_model)
        else:
            self.bert = bert_model

        for param in self.bert.parameters():
            param.requires_grad = False

        self._trainable_layers = 0

        text_dropout = float(getattr(config, 'TEXT_DROPOUT_RATE', config.DROPOUT_RATE))
        self.projection = nn.Sequential(
            nn.LayerNorm(config.TEXT_FEATURE_DIM),
            nn.Dropout(text_dropout),
            nn.Linear(config.TEXT_FEATURE_DIM, config.HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(config.DROPOUT_RATE),
        )

        self.set_trainable_layers(int(getattr(config, 'UNFREEZE_BERT_LAYERS', 0)))

    def _apply_freeze_eval_mode(self):
        """保持冻结的 BERT 子模块处于 eval 模式，避免无意义的随机 dropout 噪声。"""
        if self._trainable_layers == 0:
            self.bert.eval()
            return

        if getattr(self.bert, 'embeddings', None) is not None:
            self.bert.embeddings.eval()

        total_layers = len(self.bert.encoder.layer)
        frozen_cutoff = total_layers - self._trainable_layers
        for layer in self.bert.encoder.layer[:frozen_cutoff]:
            layer.eval()

        if getattr(self.bert, 'pooler', None) is not None:
            self.bert.pooler.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._apply_freeze_eval_mode()
        return self

    def set_trainable_layers(self, num_layers: int):
        """按层解冻 BERT encoder 末尾的 Transformer 层（0=全冻结）。"""
        for param in self.bert.parameters():
            param.requires_grad = False

        total_layers = len(self.bert.encoder.layer)
        n = max(0, min(int(num_layers), total_layers))

        if n > 0:
            for layer in self.bert.encoder.layer[-n:]:
                for param in layer.parameters():
                    param.requires_grad = True

        self._trainable_layers = n
        if self.training:
            self.bert.train(True)
        self._apply_freeze_eval_mode()

    def set_last_layers_trainable(self, enabled: bool):
        """在 warmup 和微调阶段之间按配置切换 BERT 末尾可训练层。"""
        target_layers = int(getattr(self.config, 'UNFREEZE_BERT_LAYERS', 0)) if enabled else 0
        self.set_trainable_layers(target_layers)

    def extract_pooled_features(self, input_ids, attention_mask):
        """提取掩码平均池化后的 BERT 句向量 [B, TEXT_FEATURE_DIM]。"""
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return pooled

    def forward(self, input_ids, attention_mask):
        """
        前向传播

        Args:
            input_ids: BERT输入ID [batch_size, MAX_TEXT_LENGTH]
            attention_mask: 注意力掩码 [batch_size, MAX_TEXT_LENGTH]

        Returns:
            文本特征 [batch_size, HIDDEN_DIM]
        """
        pooled = self.extract_pooled_features(input_ids, attention_mask)
        return self.projection(pooled)
