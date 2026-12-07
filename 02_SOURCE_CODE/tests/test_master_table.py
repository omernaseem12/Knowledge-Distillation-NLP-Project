"""
Unit tests for M7 master-table builder.

Uses a temporary fake results folder so tests stay offline and do not
depend on full experiment outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from build_master_table import (  # noqa: E402
    build_master_table,
    dedupe_seed_rows,
    mean_std,
    retention,
)


def test_mean_std_three_values():
    out = mean_std([0.85, 0.86, 0.87])
    assert abs(out["mean"] - 0.86) < 1e-12
    assert abs(out["std"] - float(np.std([0.85, 0.86, 0.87], ddof=1))) < 1e-12
    assert out["n"] == 3


def test_mean_std_single_value_has_zero_std():
    out = mean_std([0.93])
    assert out["mean"] == 0.93
    assert out["std"] == 0.0
    assert out["n"] == 1


def test_dedupe_seed_rows_keeps_last():
    df = pd.DataFrame(
        {
            "seed": [0, 1, 0],
            "test_accuracy": [0.1, 0.2, 0.3],
        }
    )
    out = dedupe_seed_rows(df)
    assert list(out["seed"]) == [0, 1]
    assert float(out.loc[out["seed"] == 0, "test_accuracy"].iloc[0]) == 0.3


def test_retention():
    assert abs(retention(0.86, 0.93) - (0.86 / 0.93)) < 1e-12
    assert np.isnan(retention(float("nan"), 0.93))


def _write_minimal_results(tmp_path: Path) -> Path:
    """Create the CSV/JSON files the master builder expects."""
    results = tmp_path / "results"
    results.mkdir(parents=True)

    pd.DataFrame(
        [
            {"split": "train", "accuracy": 0.99, "macro_f1": 0.99, "n_examples": 100},
            {"split": "validation", "accuracy": 0.95, "macro_f1": 0.95, "n_examples": 50},
            {"split": "test", "accuracy": 0.93, "macro_f1": 0.929, "n_examples": 20},
        ]
    ).to_csv(results / "teacher_metrics.csv", index=False)

    # Duplicate seed 0 on purpose — builder must dedupe
    pd.DataFrame(
        [
            {
                "mode": "hard",
                "seed": 0,
                "val_accuracy": 0.94,
                "val_macro_f1": 0.94,
                "test_accuracy": 0.85,
                "test_macro_f1": 0.849,
                "total_params": 11171074,
            },
            {
                "mode": "hard",
                "seed": 1,
                "val_accuracy": 0.941,
                "val_macro_f1": 0.941,
                "test_accuracy": 0.86,
                "test_macro_f1": 0.859,
                "total_params": 11171074,
            },
            {
                "mode": "hard",
                "seed": 0,
                "val_accuracy": 0.94,
                "val_macro_f1": 0.94,
                "test_accuracy": 0.85,
                "test_macro_f1": 0.849,
                "total_params": 11171074,
            },
        ]
    ).to_csv(results / "student_hard_metrics.csv", index=False)

    pd.DataFrame(
        [
            {
                "mode": "kd",
                "seed": 0,
                "temperature": 2.0,
                "alpha": 0.5,
                "val_accuracy": 0.945,
                "val_macro_f1": 0.945,
                "test_accuracy": 0.855,
                "test_macro_f1": 0.854,
                "total_params": 11171074,
            },
            {
                "mode": "kd",
                "seed": 1,
                "temperature": 2.0,
                "alpha": 0.5,
                "val_accuracy": 0.946,
                "val_macro_f1": 0.946,
                "test_accuracy": 0.865,
                "test_macro_f1": 0.864,
                "total_params": 11171074,
            },
        ]
    ).to_csv(results / "student_kd_T2p0_a0p5_metrics.csv", index=False)

    with open(results / "kd_best_config.json", "w", encoding="utf-8") as f:
        json.dump({"temperature": 2.0, "alpha": 0.5, "val_accuracy": 0.945}, f)

    pd.DataFrame(
        [
            {
                "model_name": "bert-base-uncased",
                "role": "teacher",
                "total_params": 109483778,
                "disk_size_mb": 400.0,
                "latency_bs1_median_ms": 50.0,
                "latency_bs1_p95_ms": 60.0,
                "latency_bs32_median_ms": 900.0,
                "latency_bs32_p95_ms": 1000.0,
                "throughput_bs32_examples_per_sec": 35.0,
                "compression_ratio_vs_teacher": 1.0,
                "speedup_bs1_vs_teacher": 1.0,
                "speedup_bs32_vs_teacher": 1.0,
            },
            {
                "model_name": "small-bert (hard)",
                "role": "hard_student",
                "total_params": 11171074,
                "disk_size_mb": 45.0,
                "latency_bs1_median_ms": 3.0,
                "latency_bs1_p95_ms": 3.2,
                "latency_bs32_median_ms": 55.0,
                "latency_bs32_p95_ms": 70.0,
                "throughput_bs32_examples_per_sec": 580.0,
                "compression_ratio_vs_teacher": 9.8,
                "speedup_bs1_vs_teacher": 16.0,
                "speedup_bs32_vs_teacher": 16.0,
            },
            {
                "model_name": "small-bert (KD)",
                "role": "kd_student",
                "total_params": 11171074,
                "disk_size_mb": 45.0,
                "latency_bs1_median_ms": 3.0,
                "latency_bs1_p95_ms": 3.1,
                "latency_bs32_median_ms": 54.0,
                "latency_bs32_p95_ms": 65.0,
                "throughput_bs32_examples_per_sec": 590.0,
                "compression_ratio_vs_teacher": 9.8,
                "speedup_bs1_vs_teacher": 16.0,
                "speedup_bs32_vs_teacher": 16.5,
            },
            {
                "model_name": "distilbert-base-uncased",
                "role": "distilbert_ref",
                "total_params": 66955010,
                "disk_size_mb": 268.0,
                "latency_bs1_median_ms": 23.0,
                "latency_bs1_p95_ms": 25.0,
                "latency_bs32_median_ms": 450.0,
                "latency_bs32_p95_ms": 530.0,
                "throughput_bs32_examples_per_sec": 70.0,
                "compression_ratio_vs_teacher": 1.6,
                "speedup_bs1_vs_teacher": 2.0,
                "speedup_bs32_vs_teacher": 2.0,
                # intentionally no accuracy columns
            },
        ]
    ).to_csv(results / "efficiency.csv", index=False)

    return results


def test_build_master_table_from_saved_files(tmp_path: Path):
    results = _write_minimal_results(tmp_path)
    student_cfg = {
        "model_name": "google/bert_uncased_L-4_H-256_A-4",
        "temperature": 2.0,
        "alpha": 0.5,
    }

    df, notes = build_master_table(results, student_cfg)

    assert len(df) == 6
    roles = list(df["role"])
    assert roles == [
        "teacher",
        "distilbert_ref",
        "hard_student",
        "kd_student_logit",
        "kd_student_hidden",
        "bilstm_student",
    ]

    # Optional experiments must be marked skipped when absent
    hidden = df[df["role"] == "kd_student_hidden"].iloc[0]
    bilstm = df[df["role"] == "bilstm_student"].iloc[0]
    assert hidden["status"] == "skipped"
    assert bilstm["status"] == "skipped"
    assert "SKIPPED" in notes

    # DistilBERT accuracy must stay blank (not invented)
    distil = df[df["role"] == "distilbert_ref"].iloc[0]
    assert distil["status"] == "efficiency_only"
    assert pd.isna(distil["test_accuracy_mean"])
    assert pd.isna(distil["accuracy_retention"])
    assert abs(float(distil["disk_size_mb"]) - 268.0) < 1e-9

    # Hard: two unique seeds after dedupe → mean of 0.85 and 0.86
    hard = df[df["role"] == "hard_student"].iloc[0]
    assert hard["status"] == "completed"
    assert int(hard["n_seeds"]) == 2
    assert abs(float(hard["test_accuracy_mean"]) - 0.855) < 1e-12
    assert abs(float(hard["accuracy_retention"]) - (0.855 / 0.93)) < 1e-12

    # KD: mean of 0.855 and 0.865
    kd = df[df["role"] == "kd_student_logit"].iloc[0]
    assert kd["status"] == "completed"
    assert int(kd["n_seeds"]) == 2
    assert abs(float(kd["test_accuracy_mean"]) - 0.86) < 1e-12
    assert kd["kd_tag"] == "kd_T2p0_a0p5"

    # Teacher retention is 1.0
    teacher = df[df["role"] == "teacher"].iloc[0]
    assert abs(float(teacher["test_accuracy_mean"]) - 0.93) < 1e-12
    assert float(teacher["accuracy_retention"]) == 1.0
    assert float(teacher["compression_ratio_vs_teacher"]) == 1.0


def test_build_master_table_writes_csv(tmp_path: Path, monkeypatch):
    """End-to-end: run_build writes master_table.csv."""
    from build_master_table import run_build
    import argparse

    results = _write_minimal_results(tmp_path)
    cfg_path = tmp_path / "student.yaml"
    cfg_path.write_text(
        "model_name: google/bert_uncased_L-4_H-256_A-4\n"
        "temperature: 2.0\n"
        "alpha: 0.5\n"
        f"results_dir: {results}\n",
        encoding="utf-8",
    )

    args = argparse.Namespace(
        student_config=str(cfg_path),
        results_dir=str(results),
    )
    out = run_build(args)
    assert out.is_file()
    assert out.name == "master_table.csv"
    loaded = pd.read_csv(out)
    assert "test_accuracy_mean" in loaded.columns
    assert (results / "master_table_notes.txt").is_file()
