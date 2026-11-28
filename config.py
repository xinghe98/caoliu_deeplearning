"""
========================================
配置参数模块
========================================

集中管理所有超参数和配置项
"""

import os
import torch


class Config:
    """
    训练配置类，集中管理所有超参数
    """
    # 数据相关
    # 动态获取脚本所在目录作为数据根目录，兼容本地和服务器环境
    DATA_DIR = os.path.dirname(os.path.abspath(__file__))
    DATASET_FOLDERS = ["数据集1", "数据集2", "数据集3", "数据集4", "数据集5"]
    MAX_IMAGES_PER_VIDEO = 5
    VALIDATION_FRACTION = 0.2
    EXTERNAL_TEST_FOLDERS = ["数据集3"]
    VERIFY_IMAGES_ON_LOAD = True

    # 模型相关
    IMAGE_SIZE = 224
    RESNET_WEIGHTS = "IMAGENET1K_V2"               # supports "IMAGENET1K_V2", "IMAGENET1K_V1", or None
    IMAGE_FEATURE_DIM = 2048
    TEXT_FEATURE_DIM = 768
    ATTENTION_DIM = 128
    HIDDEN_DIM = 256
    DROPOUT_RATE = 0.35
    TEXT_DROPOUT_RATE = 0.40
    IMAGE_MODALITY_DROP_PROB = 0.05
    TEXT_MODALITY_DROP_PROB = 0.10
    FREEZE_BACKBONE_BN = True
    UNFREEZE_IMAGE_BLOCKS = 1                      # 0=全冻结, 1=layer4最后1个bottleneck (~4.5M), 3=完整layer4
    UNFREEZE_BERT_LAYERS = 0                       # 0=全冻结（防止背诵标题）, 1=layer.11, 2=layer.10-11
    BERT_MODEL_NAME = 'bert-base-chinese'
    MAX_TEXT_LENGTH = 128

    # 训练与正则化相关
    BATCH_SIZE = 32
    LEARNING_RATE = 3e-4
    BACKBONE_LEARNING_RATE = 5e-6
    WARMUP_EPOCHS = 4
    NUM_EPOCHS = 25
    MIN_LR_RATIO = 0.02
    WEIGHT_DECAY = 1e-2
    LABEL_SMOOTHING = 0.02
    POS_WEIGHT_POWER = 0.5                         # 温和正样本权重: (neg/pos)^0.5，上限4.0；0.0关闭
    POS_WEIGHT_MAX = 4.0
    GRAD_CLIP_NORM = 1.0
    EARLY_STOPPING_PATIENCE = 8
    MIN_EARLY_STOP_EPOCH = 6                       # 至少训满前6轮后再允许早停
    INIT_CLASSIFIER_BIAS_FROM_PRIOR = True

    # 数据增强相关
    USE_ADVERSARIAL_AUGMENT = True
    IMAGE_SUBSAMPLE_PROB = 0.35
    TEXT_TOKEN_DROP_PROB = 0.15

    # 标签噪声过滤（脏数据剔除）
    ENABLE_OOF_NOISE_FILTER = True
    NOISE_CV_FOLDS = 5
    NOISE_MIN_SAMPLES = 60
    NOISE_MIN_OOF_ROC_AUC = 0.60
    NOISE_PRUNE_SELF_CONFIDENCE = 0.12
    NOISE_DOWNWEIGHT_SELF_CONFIDENCE = 0.25
    NOISE_MIN_SAMPLE_WEIGHT = 0.40
    NOISE_MAX_PRUNE_FRACTION = 0.08
    ENABLE_DYNAMIC_NOISE_TRIM = True
    DYNAMIC_TRIM_START_EPOCH = 4
    DYNAMIC_TRIM_FRACTION = 0.04
    DYNAMIC_TRIM_MIN_LOSS = 1.60                   # 基于先验平衡后 BCE 损失 (-log(0.20)≈1.61)，正负类对称
    DYNAMIC_LOSS_EMA_ALPHA = 0.6

    # 概率校准与决策阈值
    CALIBRATION_MIN_TEMP = 0.25
    CALIBRATION_MAX_TEMP = 5.0
    CALIBRATION_MAX_BIAS = 3.0
    CALIBRATION_L2_REG = 1e-2
    TARGET_PRECISION = 0.90
    MIN_DECISION_THRESHOLD = 0.45

    # 保存与随机种子
    MODEL_SAVE_PATH = "best_model.pth"
    RANDOM_SEED = 42


def get_device():
    """
    获取计算设备
    优先使用GPU（CUDA），其次MPS（Apple Silicon），最后CPU

    Returns:
        torch.device: 计算设备
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        print("✓ 使用 CUDA GPU 进行训练")
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
        print("✓ 使用 Apple Silicon MPS 进行训练")
    else:
        device = torch.device('cpu')
        print("✓ 使用 CPU 进行训练")
    return device
