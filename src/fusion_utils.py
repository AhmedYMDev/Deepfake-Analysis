"""Late fusion, 4-category FakeAVCeleb diagnosis, and imbalance-safe forensic metrics."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence
import numpy as np


CATEGORY_NAMES = {
    0: "RealVideo-RealAudio (Authentique)",
    1: "RealVideo-FakeAudio (Voix manipulée)",
    2: "FakeVideo-RealAudio (Visage manipulé)",
    3: "FakeVideo-FakeAudio (Visage + Voix manipulés)",
}


def sigmoid(z: float) -> float:
    """Numerically stable scalar sigmoid."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def noisy_or_fusion(p_face: float, p_voice: float) -> float:
    """
    Combine two independent forgery probabilities: P(any fake) = 1 - (1 - p_face)(1 - p_voice).
    """
    pf = float(np.clip(p_face, 0.0, 1.0))
    pv = float(np.clip(p_voice, 0.0, 1.0))
    return float(1.0 - (1.0 - pf) * (1.0 - pv))


def logistic_fusion(p_face: float, p_voice: float, w_face: float, w_voice: float, bias: float) -> float:
    """Compute calibrated logistic late-fusion probability from `(p_face, p_voice)`."""
    z = float(w_face) * float(p_face) + float(w_voice) * float(p_voice) + float(bias)
    return sigmoid(z)


def logit(p, eps: float = 1e-6):
    """Numerically safe logit for scalars or arrays."""
    q = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    out = np.log(q) - np.log1p(-q)
    return float(out) if out.ndim == 0 else out


def platt_calibrate(p, a: float = 1.0, b: float = 0.0):
    """Platt scaling fitted on validation: `sigmoid(a * logit(p) + b)` (identity when a=1, b=0)."""
    z = float(a) * np.asarray(logit(p), dtype=np.float64) + float(b)
    out = 1.0 / (1.0 + np.exp(-z))
    return float(out) if np.ndim(out) == 0 else out


def or_margin_score(p_face_cal, p_voice_cal, face_threshold: float, voice_threshold: float):
    """
    Score of the OR fusion rule: `max(logit(p_face) - logit(t_face), logit(p_voice) - logit(t_voice))`.

    `score >= 0`  <=>  face is FAKE **or** voice is FAKE (each against its validation threshold),
    which is exactly the definition of `binary_label` (categories B, C, D are fake). Being a
    continuous score, it also yields an honest ROC-AUC / EER for the decision that is deployed.
    """
    mf = np.asarray(logit(p_face_cal)) - logit(face_threshold)
    mv = np.asarray(logit(p_voice_cal)) - logit(voice_threshold)
    out = np.maximum(mf, mv)
    return float(out) if np.ndim(out) == 0 else out


def predict_multimodal_verdict(
    p_face: float,
    p_voice: Optional[float],
    face_threshold: float = 0.5,
    voice_threshold: float = 0.5,
    face_calib: Optional[Dict[str, float]] = None,
    voice_calib: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    """
    Unimodal + multimodal verdicts with the validation-calibrated OR rule (same rule as notebook 04).

    `p_face` / `p_voice` are raw model probabilities; `*_calib = {"a": .., "b": ..}` are the Platt
    parameters and `*_threshold` the thresholds on calibrated probabilities, all fitted on validation.
    `p_global = sigmoid(OR-margin)`, so `p_global >= 0.5` <=> global FAKE. Handles `p_voice=None`.
    """
    fc = face_calib or {"a": 1.0, "b": 0.0}
    pf = platt_calibrate(float(np.clip(p_face, 0.0, 1.0)), fc["a"], fc["b"])
    face_fake = int(pf >= float(face_threshold))

    if p_voice is None:
        margin = float(logit(pf) - logit(face_threshold))
        return {
            "p_face": round(pf, 4),
            "p_voice": None,
            "p_global": round(sigmoid(margin), 4),
            "face_verdict": "FAKE" if face_fake else "REAL",
            "voice_verdict": "INDISPONIBLE",
            "global_verdict": "FAKE" if face_fake else "REAL",
            "predicted_category": 2 if face_fake else 0,
            "diagnosis": "Visage manipulé (piste audio absente)" if face_fake else "Visage authentique (piste audio absente)",
            "audio_available": False,
        }

    vc = voice_calib or {"a": 1.0, "b": 0.0}
    pv = platt_calibrate(float(np.clip(p_voice, 0.0, 1.0)), vc["a"], vc["b"])
    voice_fake = int(pv >= float(voice_threshold))
    margin = or_margin_score(pf, pv, face_threshold, voice_threshold)
    global_fake = int(margin >= 0.0)
    cat_id = 2 * face_fake + voice_fake

    return {
        "p_face": round(pf, 4),
        "p_voice": round(pv, 4),
        "p_global": round(sigmoid(margin), 4),
        "face_verdict": "FAKE" if face_fake else "REAL",
        "voice_verdict": "FAKE" if voice_fake else "REAL",
        "global_verdict": "FAKE" if global_fake else "REAL",
        "predicted_category": cat_id,
        "diagnosis": CATEGORY_NAMES[cat_id],
        "audio_available": True,
    }


def compute_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """
    Compute binary ROC-AUC exactly using average ranks (handles ties properly, zero external deps).
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative samples.")

    # Average-rank Mann-Whitney U statistic
    order = np.argsort(s, kind="mergesort")
    sorted_scores = s[order]
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    pos_rank_sum = float(np.sum(ranks[y == 1]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def compute_eer(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute Equal Error Rate (EER) where False Positive Rate == False Negative Rate."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("EER requires both positive and negative samples.")

    thresholds = np.unique(np.concatenate(([s.min() - 1e-6], s, [s.max() + 1e-6])))
    best_diff = float("inf")
    best_eer = 1.0
    for t in thresholds:
        preds = s >= t
        fpr = float(np.sum((preds == 1) & (y == 0))) / n_neg
        fnr = float(np.sum((preds == 0) & (y == 1))) / n_pos
        diff = abs(fpr - fnr)
        if diff < best_diff:
            best_diff = diff
            best_eer = 0.5 * (fpr + fnr)
    return float(best_eer)


def compute_balanced_accuracy_and_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
) -> Dict[str, float]:
    """Compute balanced accuracy and macro-F1 for imbalanced binary evaluation."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)

    recalls = []
    f1s = []
    for cls in (0, 1):
        tp = int(np.sum((y == cls) & (p == cls)))
        fn = int(np.sum((y == cls) & (p != cls)))
        fp = int(np.sum((y != cls) & (p == cls)))
        rec = tp / max(1, tp + fn)
        prec = tp / max(1, tp + fp)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)

    return {
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
    }


def evaluate_binary_predictions(y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    """Return full imbalance-aware metrics dictionary for binary deepfake predictions."""
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    y_pred = (s >= float(threshold)).astype(int)
    cls_metrics = compute_balanced_accuracy_and_macro_f1(y, y_pred)
    return {
        "roc_auc": round(compute_roc_auc(y, s), 4),
        "eer": round(compute_eer(y, s), 4),
        "balanced_accuracy": round(cls_metrics["balanced_accuracy"], 4),
        "macro_f1": round(cls_metrics["macro_f1"], 4),
        "threshold": round(float(threshold), 4),
    }


def bootstrap_ci_by_group(
    y_true: Sequence[int],
    y_score: Sequence[float],
    groups: Sequence[str],
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """
    95 % confidence interval of `metric_fn(y, s)` by resampling *identities* with replacement
    (cluster bootstrap): videos of one person are correlated, so resampling videos would be optimistic.
    Resamples lacking one of the two classes are skipped.
    """
    y = np.asarray(y_true, dtype=int)
    s = np.asarray(y_score, dtype=float)
    g = np.asarray(groups).astype(str)
    uniq = np.unique(g)
    idx_by_group = {k: np.flatnonzero(g == k) for k in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(int(n_boot)):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_by_group[k] for k in pick])
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(float(metric_fn(y[idx], s[idx])))
    point = float(metric_fn(y, s))
    if not vals:
        return {"value": point, "ci_low": float("nan"), "ci_high": float("nan")}
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"value": point, "ci_low": float(lo), "ci_high": float(hi)}
