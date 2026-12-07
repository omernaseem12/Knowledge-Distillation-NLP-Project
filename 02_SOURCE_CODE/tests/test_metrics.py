"""Unit tests for metrics helpers (McNemar, retention)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metrics import mcnemar_kd_vs_hard, retention_ratio, summarize_seed_metrics  # noqa: E402


def test_retention_ratio():
    assert abs(retention_ratio(0.86, 0.93) - (0.86 / 0.93)) < 1e-9


def test_mcnemar_identical_predictions_high_pvalue():
    """If KD and hard always match, there is nothing to test → p-value is 1."""
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    preds = np.array([0, 1, 0, 1, 1, 1, 0, 0])
    out = mcnemar_kd_vs_hard(preds, preds, labels, exact=True)
    assert out["n_discordant"] == 0
    assert out["pvalue"] == 1.0
    assert out["significant_0_05"] is False


def test_mcnemar_detects_difference():
    """When KD is clearly better on several examples, p-value should drop."""
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1] * 5)
    hard = labels.copy()
    # Flip many hard predictions to wrong
    hard[:20] = 1 - hard[:20]
    kd = labels.copy()  # KD perfect
    out = mcnemar_kd_vs_hard(kd, hard, labels, exact=True)
    assert out["kd_only_correct"] > 0
    assert out["pvalue"] < 0.05
    assert out["significant_0_05"] is True


def test_summarize_seed_metrics():
    rows = [
        {"val_accuracy": 0.90, "test_accuracy": 0.85},
        {"val_accuracy": 0.92, "test_accuracy": 0.87},
        {"val_accuracy": 0.91, "test_accuracy": 0.86},
    ]
    summary = summarize_seed_metrics(rows)
    assert summary["n_seeds"] == 3
    assert abs(summary["test_accuracy_mean"] - np.mean([0.85, 0.87, 0.86])) < 1e-9
