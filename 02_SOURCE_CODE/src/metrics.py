"""
Evaluation helpers (accuracy, retention, McNemar).

Used by Milestone M4 when we compare KD predictions to the hard-label baseline.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar


def classification_scores(
    labels: np.ndarray,
    preds: np.ndarray,
) -> Dict[str, float]:
    """Accuracy and macro-F1 for one split."""
    labels = np.asarray(labels).astype(np.int64).reshape(-1)
    preds = np.asarray(preds).astype(np.int64).reshape(-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "n_examples": int(len(labels)),
    }


def retention_ratio(student_acc: float, teacher_acc: float) -> float:
    """
    How much of the teacher's accuracy the student keeps.

    retention = student_acc / teacher_acc
    """
    if teacher_acc <= 0:
        raise ValueError(f"teacher_acc must be > 0, got {teacher_acc}")
    return float(student_acc / teacher_acc)


def mcnemar_kd_vs_hard(
    preds_kd: np.ndarray,
    preds_hard: np.ndarray,
    labels: np.ndarray,
    exact: bool = True,
) -> Dict[str, Any]:
    """
    Paired McNemar test: does KD get different correctness than hard-label?

    Contingency table (blueprint Section 7):
                hard correct | hard wrong
    KD correct |     a       |     b
    KD wrong   |     c       |     d

    We care about the off-diagonal cells b and c (disagreements).
    """
    preds_kd = np.asarray(preds_kd).astype(np.int64).reshape(-1)
    preds_hard = np.asarray(preds_hard).astype(np.int64).reshape(-1)
    labels = np.asarray(labels).astype(np.int64).reshape(-1)

    if not (len(preds_kd) == len(preds_hard) == len(labels)):
        raise ValueError(
            "Length mismatch: "
            f"kd={len(preds_kd)}, hard={len(preds_hard)}, labels={len(labels)}"
        )

    kd_correct = preds_kd == labels
    hard_correct = preds_hard == labels

    # a: both right, b: KD right / hard wrong, c: KD wrong / hard right, d: both wrong
    a = int(np.sum(kd_correct & hard_correct))
    b = int(np.sum(kd_correct & ~hard_correct))
    c = int(np.sum(~kd_correct & hard_correct))
    d = int(np.sum(~kd_correct & ~hard_correct))
    table = np.array([[a, b], [c, d]], dtype=np.int64)

    # exact=True uses the binomial exact test (good for small discordant counts)
    result = mcnemar(table, exact=exact)
    pvalue = float(result.pvalue)

    return {
        "table": table,
        "both_correct": a,
        "kd_only_correct": b,
        "hard_only_correct": c,
        "both_wrong": d,
        "n_discordant": b + c,
        "pvalue": pvalue,
        "significant_0_05": bool(pvalue < 0.05),
        "kd_accuracy": float(np.mean(kd_correct)),
        "hard_accuracy": float(np.mean(hard_correct)),
    }


def summarize_seed_metrics(rows: list) -> Dict[str, float]:
    """Mean and std of test/val accuracy over seeds."""
    if not rows:
        raise ValueError("No rows to summarize")
    val = np.array([r["val_accuracy"] for r in rows], dtype=np.float64)
    test = np.array([r["test_accuracy"] for r in rows], dtype=np.float64)
    return {
        "n_seeds": int(len(rows)),
        "val_accuracy_mean": float(val.mean()),
        "val_accuracy_std": float(val.std(ddof=1) if len(val) > 1 else 0.0),
        "test_accuracy_mean": float(test.mean()),
        "test_accuracy_std": float(test.std(ddof=1) if len(test) > 1 else 0.0),
    }
