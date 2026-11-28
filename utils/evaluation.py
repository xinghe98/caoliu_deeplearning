"""Binary classification metrics, threshold selection and probability calibration."""

import math
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, f1_score, fbeta_score, log_loss,
    precision_recall_fscore_support, roc_auc_score,
)


def apply_calibration(logits, temperature=1.0, bias=0.0):
    """Apply temperature + bias (Platt) calibration with numerically stable sigmoid."""
    scaled = np.asarray(logits, dtype=float) / max(float(temperature), 1e-6) + float(bias)
    clipped = np.clip(scaled, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def apply_temperature(logits, temperature=1.0, bias=0.0):
    """Apply calibration (backward-compatible alias for apply_calibration)."""
    return apply_calibration(logits, temperature=temperature, bias=bias)


def fit_calibration(
    logits,
    labels,
    *,
    min_temp=0.25,
    max_temp=5.0,
    max_bias=3.0,
    l2_reg=1e-2,
) -> tuple[float, float]:
    """Fit regularized Platt scaling p = sigmoid(logit / T + b) on validation logits."""
    logits_t = torch.as_tensor(logits, dtype=torch.float32).reshape(-1)
    labels_t = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)
    if len(logits_t) < 10 or len(logits_t) != len(labels_t):
        return (1.0, 0.0)
    if not (torch.isfinite(logits_t).all() and torch.isfinite(labels_t).all()):
        return (1.0, 0.0)
    if labels_t.min() == labels_t.max():
        return (1.0, 0.0)

    with torch.no_grad():
        raw_loss = float(F.binary_cross_entropy_with_logits(logits_t, labels_t).item())
    if not math.isfinite(raw_loss):
        return (1.0, 0.0)

    log_temperature = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    bias = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))
    optimizer = torch.optim.LBFGS(
        [log_temperature, bias],
        lr=0.1,
        max_iter=60,
        line_search_fn='strong_wolfe',
    )

    def closure():
        optimizer.zero_grad()
        scaled_logits = logits_t / log_temperature.exp() + bias
        bce = F.binary_cross_entropy_with_logits(scaled_logits, labels_t)
        reg = float(l2_reg) * (log_temperature.pow(2) + bias.pow(2))
        loss = (bce + reg).squeeze()
        loss.backward()
        return loss

    optimizer.step(closure)

    with torch.no_grad():
        raw_temp = float(log_temperature.detach().exp().item())
        raw_bias = float(bias.detach().item())

    if not (math.isfinite(raw_temp) and math.isfinite(raw_bias)):
        return (1.0, 0.0)

    temperature = float(min(max(raw_temp, float(min_temp)), float(max_temp)))
    bias_val = float(min(max(raw_bias, -float(max_bias)), float(max_bias)))

    with torch.no_grad():
        calibrated_loss = float(
            F.binary_cross_entropy_with_logits(logits_t / temperature + bias_val, labels_t).item()
        )
    if not math.isfinite(calibrated_loss) or calibrated_loss > raw_loss + 1e-6:
        return (1.0, 0.0)

    return (temperature, bias_val)


def fit_temperature(logits, labels, **kwargs) -> float:
    """Fit calibration and return only the temperature parameter."""
    return fit_calibration(logits, labels, **kwargs)[0]


def select_threshold(labels, probabilities, target_precision=0.90):
    """Maximise recall subject to precision target, otherwise maximise F0.5."""
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], probabilities)))
    scored = []
    for threshold in candidates:
        predictions = (probabilities >= threshold).astype(int)
        precision, recall, _, _ = precision_recall_fscore_support(
            labels, predictions, average='binary', zero_division=0
        )
        f05 = fbeta_score(labels, predictions, beta=0.5, zero_division=0)
        scored.append((float(threshold), float(precision), float(recall), float(f05)))
    feasible = [row for row in scored if row[1] >= target_precision and row[2] > 0]
    if feasible:
        threshold, precision, recall, f05 = max(feasible, key=lambda row: (row[2], row[1], row[3]))
        return threshold, {'selection': 'precision_constraint', 'precision': precision, 'recall': recall, 'f0_5': f05}
    threshold, precision, recall, f05 = max(scored, key=lambda row: (row[3], row[1], row[2]))
    return threshold, {'selection': 'best_f0_5', 'precision': precision, 'recall': recall, 'f0_5': f05}


def binary_metrics(labels, probabilities, threshold=0.5):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='binary', zero_division=0
    )
    uncertain_40_60 = float(((probabilities >= 0.40) & (probabilities <= 0.60)).mean()) if len(probabilities) else 0.0
    uncertain_35_65 = float(((probabilities >= 0.35) & (probabilities <= 0.65)).mean()) if len(probabilities) else 0.0
    prob_min = float(probabilities.min()) if len(probabilities) else 0.0
    prob_max = float(probabilities.max()) if len(probabilities) else 0.0
    prob_mean = float(probabilities.mean()) if len(probabilities) else 0.0
    prob_std = float(probabilities.std()) if len(probabilities) else 0.0

    pos_mask = labels == 1
    neg_mask = labels == 0
    pos_prob_mean = float(probabilities[pos_mask].mean()) if pos_mask.any() else None
    neg_prob_mean = float(probabilities[neg_mask].mean()) if neg_mask.any() else None
    prob_separation = (
        float(pos_prob_mean - neg_prob_mean)
        if pos_prob_mean is not None and neg_prob_mean is not None
        else None
    )
    blurry_warning = bool(
        uncertain_40_60 > 0.30
        or (prob_separation is not None and prob_separation < 0.08)
        or (len(probabilities) > 0 and prob_max < float(threshold))
    )

    metrics = {
        'threshold': float(threshold),
        'accuracy': float(accuracy_score(labels, predictions)),
        'balanced_accuracy': float(balanced_accuracy_score(labels, predictions)),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'f0_5': float(fbeta_score(labels, predictions, beta=0.5, zero_division=0)),
        'brier_score': float(brier_score_loss(labels, probabilities)),
        'log_loss': float(log_loss(labels, np.clip(probabilities, 1e-6, 1 - 1e-6), labels=[0, 1])),
        'positive_rate': float(predictions.mean()),
        'prob_min': prob_min,
        'prob_max': prob_max,
        'prob_mean': prob_mean,
        'prob_std': prob_std,
        'uncertain_rate_40_60': uncertain_40_60,
        'uncertain_rate_35_65': uncertain_35_65,
        'pos_prob_mean': pos_prob_mean,
        'neg_prob_mean': neg_prob_mean,
        'prob_separation': prob_separation,
        'blurry_warning': blurry_warning,
        'probability_quantiles': {
            str(q): float(np.quantile(probabilities, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        },
    }
    if len(np.unique(labels)) == 2:
        metrics['pr_auc'] = float(average_precision_score(labels, probabilities))
        metrics['roc_auc'] = float(roc_auc_score(labels, probabilities))
    else:
        metrics['pr_auc'] = math.nan
        metrics['roc_auc'] = math.nan
    return metrics
