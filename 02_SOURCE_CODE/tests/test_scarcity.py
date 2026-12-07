"""
Unit tests for M6 label-scarcity helpers.

These checks stay offline and do not train full models.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from datasets import Dataset

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_scarcity import build_comparison_table  # noqa: E402
from train_student import (  # noqa: E402
    apply_train_label_fraction,
    format_fraction_tag,
    get_or_create_train_subset_indices,
    normalize_label_fraction,
    run_tag,
)


def test_normalize_label_fraction_accepts_allowed_values():
    assert normalize_label_fraction(0.01) == 0.01
    assert normalize_label_fraction(0.1) == 0.10
    assert normalize_label_fraction(0.10) == 0.10
    assert normalize_label_fraction(1.0) == 1.00
    assert normalize_label_fraction(1.00) == 1.00


def test_normalize_label_fraction_rejects_other_values():
    with pytest.raises(ValueError):
        normalize_label_fraction(0.05)
    with pytest.raises(ValueError):
        normalize_label_fraction(0.5)


def test_run_tag_preserves_m4_names_without_fraction():
    assert run_tag(False, 2.0, 0.5) == "hard"
    assert run_tag(True, 2.0, 0.5) == "kd_T2p0_a0p5"


def test_run_tag_appends_fraction_for_scarcity():
    assert run_tag(False, 2.0, 0.5, label_fraction=0.01) == "hard_f0p01"
    assert run_tag(True, 2.0, 0.5, label_fraction=0.10) == "kd_T2p0_a0p5_f0p10"
    assert run_tag(True, 2.0, 0.5, label_fraction=1.00) == "kd_T2p0_a0p5_f1p00"
    assert format_fraction_tag(0.01) == "0p01"


def test_subset_indices_are_deterministic_and_shared(tmp_path: Path):
    """Hard and KD must get the exact same indices for one fraction."""
    n_train = 1000
    idx_a, path_a = get_or_create_train_subset_indices(
        n_train=n_train,
        label_fraction=0.01,
        subset_seed=42,
        indices_dir=tmp_path,
    )
    idx_b, path_b = get_or_create_train_subset_indices(
        n_train=n_train,
        label_fraction=0.01,
        subset_seed=999,  # ignored on reload — file already exists
        indices_dir=tmp_path,
    )
    assert path_a == path_b
    assert len(idx_a) == 10
    assert np.array_equal(idx_a, idx_b)
    assert np.all(np.diff(idx_a) > 0)  # sorted, unique


def test_apply_train_label_fraction_keeps_val_test(tmp_path: Path):
    splits = {
        "train": Dataset.from_dict(
            {
                "input_ids": [[i] for i in range(100)],
                "attention_mask": [[1] for _ in range(100)],
                "label": [i % 2 for i in range(100)],
                "teacher_logits": [[0.1, 0.9] for _ in range(100)],
            }
        ),
        "validation": Dataset.from_dict(
            {
                "input_ids": [[0], [1]],
                "attention_mask": [[1], [1]],
                "label": [0, 1],
            }
        ),
        "test": Dataset.from_dict(
            {
                "input_ids": [[2], [3], [4]],
                "attention_mask": [[1], [1], [1]],
                "label": [1, 0, 1],
            }
        ),
    }
    new_splits, indices, _path = apply_train_label_fraction(
        splits,
        label_fraction=0.10,
        subset_seed=42,
        indices_dir=tmp_path,
    )
    assert len(new_splits["train"]) == 10
    assert len(new_splits["validation"]) == 2
    assert len(new_splits["test"]) == 3
    # Soft labels stay aligned with the selected rows
    assert "teacher_logits" in new_splits["train"].column_names
    assert len(indices) == 10


def test_build_comparison_table_includes_delta():
    rows = []
    for seed in (0, 1, 2):
        rows.append(
            {
                "mode": "hard",
                "seed": seed,
                "label_fraction": 0.01,
                "n_train_used": 623,
                "val_accuracy": 0.70 + 0.01 * seed,
                "test_accuracy": 0.60 + 0.01 * seed,
            }
        )
        rows.append(
            {
                "mode": "kd",
                "seed": seed,
                "label_fraction": 0.01,
                "n_train_used": 623,
                "val_accuracy": 0.75 + 0.01 * seed,
                "test_accuracy": 0.66 + 0.01 * seed,
            }
        )
    comparison = build_comparison_table(pd.DataFrame(rows))
    modes = set(comparison["mode"].tolist())
    assert "hard" in modes and "kd" in modes and "kd_minus_hard" in modes
    delta = comparison[comparison["mode"] == "kd_minus_hard"].iloc[0]
    assert abs(delta["test_accuracy_mean"] - 0.06) < 1e-9
