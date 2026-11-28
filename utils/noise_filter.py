"""Training-only label noise detection and dynamic loss-based sample suppression."""

import inspect
import math
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler


def _to_flat_list(values):
    """Convert tensor, ndarray, or iterable into a flat Python list."""
    if torch.is_tensor(values):
        return values.detach().cpu().reshape(-1).tolist()
    if isinstance(values, np.ndarray):
        return values.reshape(-1).tolist()
    return list(values)


def _skipped_oof_result(
    n_samples: int,
    reason: str,
    *,
    oof_roc_auc: float | None = None,
    balanced_oof_prob: np.ndarray | None = None,
    self_confidence: np.ndarray | None = None,
) -> dict:
    keep_mask = np.ones(n_samples, dtype=bool)
    sample_weights = np.ones(n_samples, dtype=np.float64)
    if balanced_oof_prob is None:
        balanced_oof_prob = np.full(n_samples, 0.5, dtype=np.float64)
    if self_confidence is None:
        self_confidence = np.full(n_samples, 0.5, dtype=np.float64)
    return {
        'applied': False,
        'reason': reason,
        'oof_roc_auc': oof_roc_auc,
        'keep_mask': keep_mask,
        'sample_weights': sample_weights,
        'balanced_oof_prob': balanced_oof_prob,
        'self_confidence': self_confidence,
        'actions': ['kept'] * n_samples,
        'summary': {
            'total': int(n_samples),
            'excluded': 0,
            'downweighted': 0,
            'kept': int(n_samples),
            'excluded_pos': 0,
            'excluded_neg': 0,
        },
    }


def detect_label_noise_oof(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    n_splits: int = 5,
    min_samples: int = 60,
    min_oof_roc_auc: float = 0.60,
    prune_self_confidence: float = 0.20,
    downweight_self_confidence: float = 0.35,
    min_sample_weight: float = 0.30,
    max_prune_fraction: float = 0.15,
    random_state: int = 42,
) -> dict:
    """Out-of-fold Confident Learning label noise detection on training data only.

    Uses a class-balanced linear probe with StratifiedGroupKFold so duplicate content
    groups cannot leak across folds and minority positives are not penalized by class
    imbalance.
    """
    features_arr = np.asarray(features, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=int).reshape(-1)
    groups_arr = np.asarray(groups).reshape(-1)
    n_samples = len(labels_arr)

    if features_arr.ndim != 2 or features_arr.shape[0] != n_samples or len(groups_arr) != n_samples:
        raise ValueError(
            f'Shape mismatch: features={features_arr.shape}, labels={labels_arr.shape}, groups={groups_arr.shape}'
        )
    if features_arr.shape[1] == 0:
        return _skipped_oof_result(n_samples, 'empty_features')
    if n_samples < int(min_samples):
        return _skipped_oof_result(n_samples, f'insufficient_samples ({n_samples} < {min_samples})')

    unique_labels = np.unique(labels_arr)
    if len(unique_labels) < 2 or not set(unique_labels.tolist()).issubset({0, 1}):
        return _skipped_oof_result(n_samples, 'single_class_or_non_binary')

    pos_groups = len(np.unique(groups_arr[labels_arr == 1]))
    neg_groups = len(np.unique(groups_arr[labels_arr == 0]))
    total_groups = len(np.unique(groups_arr))
    effective_splits = min(int(n_splits), total_groups, pos_groups, neg_groups)
    if effective_splits < 2:
        return _skipped_oof_result(
            n_samples,
            f'insufficient_groups_per_class (pos_groups={pos_groups}, neg_groups={neg_groups})',
        )

    if not np.isfinite(features_arr).all():
        features_arr = np.nan_to_num(features_arr, nan=0.0, posinf=0.0, neginf=0.0)

    splitter = StratifiedGroupKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=random_state,
    )
    balanced_oof_prob = np.full(n_samples, np.nan, dtype=np.float64)

    for train_idx, val_idx in splitter.split(features_arr, labels_arr, groups_arr):
        y_train = labels_arr[train_idx]
        if len(np.unique(y_train)) < 2:
            return _skipped_oof_result(n_samples, 'degenerate_fold_split')
        min_class_count = int(min((y_train == 0).sum(), (y_train == 1).sum()))
        if min_class_count >= 6:
            inner_cv = StratifiedKFold(
                n_splits=min(3, min_class_count),
                shuffle=True,
                random_state=random_state,
            )
            cv_kwargs = {
                'Cs': (0.2, 0.5, 1.0, 2.0, 5.0, 10.0),
                'cv': inner_cv,
                'scoring': 'neg_log_loss',
                'class_weight': 'balanced',
                'max_iter': 1000,
                'random_state': random_state,
            }
            cv_params = inspect.signature(LogisticRegressionCV.__init__).parameters
            if 'l1_ratios' in cv_params:
                cv_kwargs['l1_ratios'] = (0.0,)
            if 'use_legacy_attributes' in cv_params:
                cv_kwargs['use_legacy_attributes'] = False
            clf = LogisticRegressionCV(**cv_kwargs)
        else:
            clf = LogisticRegression(
                C=2.0,
                class_weight='balanced',
                max_iter=1000,
                random_state=random_state,
            )
        pipeline = Pipeline([
            ('scaler', StandardScaler()),
            ('normalizer', Normalizer(norm='l2')),
            ('clf', clf),
        ])
        pipeline.fit(features_arr[train_idx], y_train)
        proba = pipeline.predict_proba(features_arr[val_idx])
        classes = pipeline.named_steps['clf'].classes_
        pos_col = int(np.where(classes == 1)[0][0])
        balanced_oof_prob[val_idx] = proba[:, pos_col]

    if not np.isfinite(balanced_oof_prob).all():
        return _skipped_oof_result(n_samples, 'non_finite_oof_predictions')

    self_confidence = np.where(labels_arr == 1, balanced_oof_prob, 1.0 - balanced_oof_prob)
    oof_roc_auc = float(roc_auc_score(labels_arr, balanced_oof_prob))

    if not math.isfinite(oof_roc_auc) or oof_roc_auc < float(min_oof_roc_auc):
        return _skipped_oof_result(
            n_samples,
            f'low_oof_roc_auc ({oof_roc_auc:.4f} < {float(min_oof_roc_auc):.4f})',
            oof_roc_auc=oof_roc_auc,
            balanced_oof_prob=balanced_oof_prob,
            self_confidence=self_confidence,
        )

    keep_mask = np.ones(n_samples, dtype=bool)
    sample_weights = np.ones(n_samples, dtype=np.float64)

    for cls in (0, 1):
        cls_indices = np.where(labels_arr == cls)[0]
        class_count = len(cls_indices)
        max_prune = min(
            int(math.floor(class_count * float(max_prune_fraction))),
            max(0, class_count - 2),
        )
        if max_prune <= 0:
            continue
        candidates = [
            int(idx) for idx in cls_indices
            if self_confidence[idx] < float(prune_self_confidence)
        ]
        candidates.sort(key=lambda idx: (float(self_confidence[idx]), idx))
        for idx in candidates[:max_prune]:
            keep_mask[idx] = False
            sample_weights[idx] = 0.0

    min_w = float(min_sample_weight)
    prune_th = float(prune_self_confidence)
    down_th = float(downweight_self_confidence)
    span = down_th - prune_th

    for idx in range(n_samples):
        if not keep_mask[idx]:
            continue
        conf = float(self_confidence[idx])
        if conf < down_th:
            if span > 1e-12:
                ratio = (conf - prune_th) / span
                weight = min_w + (1.0 - min_w) * ratio
            else:
                weight = min_w
            sample_weights[idx] = float(np.clip(weight, min_w, 1.0))

    actions = []
    for idx in range(n_samples):
        if not keep_mask[idx]:
            actions.append('excluded')
        elif sample_weights[idx] < 1.0 - 1e-12:
            actions.append('downweighted')
        else:
            actions.append('kept')

    excluded_mask = ~keep_mask
    summary = {
        'total': int(n_samples),
        'excluded': int(excluded_mask.sum()),
        'downweighted': int(sum(1 for action in actions if action == 'downweighted')),
        'kept': int(sum(1 for action in actions if action == 'kept')),
        'excluded_pos': int((excluded_mask & (labels_arr == 1)).sum()),
        'excluded_neg': int((excluded_mask & (labels_arr == 0)).sum()),
    }

    return {
        'applied': True,
        'reason': 'applied',
        'oof_roc_auc': oof_roc_auc,
        'keep_mask': keep_mask,
        'sample_weights': sample_weights,
        'balanced_oof_prob': balanced_oof_prob,
        'self_confidence': self_confidence,
        'actions': actions,
        'summary': summary,
    }


class DynamicLossTracker:
    """Track per-sample EMA of unsmoothed BCE loss to suppress persistent noisy labels."""

    def __init__(self, ema_alpha: float = 0.6):
        self.ema_alpha = float(ema_alpha)
        self.ema_losses: dict[int, float] = {}
        self.sample_labels: dict[int, int] = {}
        self.seen_counts: dict[int, int] = {}

    def update(self, sample_indices, per_sample_losses, labels) -> None:
        indices = _to_flat_list(sample_indices)
        losses = _to_flat_list(per_sample_losses)
        label_list = _to_flat_list(labels)
        if not (len(indices) == len(losses) == len(label_list)):
            raise ValueError(
                f'Length mismatch in update: indices={len(indices)}, losses={len(losses)}, labels={len(label_list)}'
            )
        for raw_idx, raw_loss, raw_lbl in zip(indices, losses, label_list):
            loss = float(raw_loss)
            if not math.isfinite(loss):
                continue
            idx = int(raw_idx)
            lbl = int(round(float(raw_lbl)))
            if idx in self.ema_losses:
                self.ema_losses[idx] = self.ema_alpha * loss + (1.0 - self.ema_alpha) * self.ema_losses[idx]
            else:
                self.ema_losses[idx] = loss
            self.sample_labels[idx] = lbl
            self.seen_counts[idx] = self.seen_counts.get(idx, 0) + 1

    def compute_dynamic_weights(
        self,
        epoch: int,
        *,
        start_epoch: int = 3,
        trim_fraction: float = 0.05,
        min_loss: float = 1.05,
    ) -> dict[int, float]:
        if epoch < int(start_epoch) or float(trim_fraction) <= 0.0 or not self.ema_losses:
            return {}

        result: dict[int, float] = {}
        for cls in (0, 1):
            cls_indices = [
                idx for idx, lbl in self.sample_labels.items()
                if lbl == cls and idx in self.ema_losses
            ]
            max_trim = min(
                int(math.floor(len(cls_indices) * float(trim_fraction))),
                max(0, len(cls_indices) - 2),
            )
            if max_trim <= 0:
                continue
            candidates = [
                idx for idx in cls_indices
                if self.ema_losses[idx] >= float(min_loss)
            ]
            candidates.sort(key=lambda idx: (-self.ema_losses[idx], idx))
            for idx in candidates[:max_trim]:
                result[idx] = 0.0
        return result

    def get_high_loss_summary(self, min_loss: float = 1.05) -> list[dict]:
        rows = [
            {
                'sample_idx': int(idx),
                'label': int(self.sample_labels[idx]),
                'ema_loss': float(loss),
                'seen_epochs': int(self.seen_counts.get(idx, 0)),
            }
            for idx, loss in self.ema_losses.items()
            if loss >= float(min_loss)
        ]
        rows.sort(key=lambda item: (-item['ema_loss'], item['sample_idx']))
        return rows
