"""
Unit tests for F1–F5 plot helpers.

Uses temporary fake CSVs so tests stay offline and do not invent project metrics.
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

from plots import (  # noqa: E402
    generate_all_figures,
    mean_ci_95,
    paired_kd_minus_hard,
    prepare_accuracy_latency_table,
    prepare_efficiency_bar_table,
    prepare_kd_improvement_table,
    prepare_scarcity_plot_table,
    plot_accuracy_vs_latency,
    plot_kd_improvement_ci,
    plot_model_efficiency,
    plot_scarcity_curve,
    plot_t_alpha_heatmap,
)


def test_mean_ci_95_three_seeds():
    # Known: mean=0, sample std with ddof=1 for [-1,0,1] is 1.0
    out = mean_ci_95([-1.0, 0.0, 1.0])
    assert abs(out["mean"] - 0.0) < 1e-12
    assert abs(out["std"] - 1.0) < 1e-12
    assert out["n"] == 3
    # t_crit(df=2, 0.975) ≈ 4.303 → half ≈ 4.303 / sqrt(3)
    assert abs(out["ci95_half"] - (4.302652729911275 / np.sqrt(3))) < 1e-6


def test_paired_kd_minus_hard_aligns_seeds():
    hard = pd.DataFrame(
        {"seed": [0, 1, 2, 0], "test_accuracy": [0.80, 0.82, 0.81, 0.80]}
    )
    kd = pd.DataFrame(
        {"seed": [2, 0, 1], "test_accuracy": [0.83, 0.81, 0.84]}
    )
    paired = paired_kd_minus_hard(hard, kd)
    assert list(paired["seed"]) == [0, 1, 2]
    assert abs(float(paired.loc[paired["seed"] == 0, "delta"].iloc[0]) - 0.01) < 1e-12
    assert abs(float(paired.loc[paired["seed"] == 1, "delta"].iloc[0]) - 0.02) < 1e-12


def test_prepare_accuracy_latency_omits_distilbert_without_acc():
    eff = pd.DataFrame(
        [
            {
                "role": "teacher",
                "latency_bs1_median_ms": 50.0,
                "test_accuracy": 0.93,
                "total_params": 1e8,
                "disk_size_mb": 400.0,
            },
            {
                "role": "distilbert_ref",
                "latency_bs1_median_ms": 23.0,
                # no accuracy
                "total_params": 6e7,
                "disk_size_mb": 268.0,
            },
            {
                "role": "hard_student",
                "latency_bs1_median_ms": 3.0,
                "test_accuracy": 0.85,
                "total_params": 1e7,
                "disk_size_mb": 45.0,
            },
        ]
    )
    table = prepare_accuracy_latency_table(eff)
    assert set(table["role"]) == {"teacher", "distilbert_ref", "hard_student"}
    assert bool(table.loc[table["role"] == "teacher", "has_accuracy"].iloc[0])
    assert not bool(table.loc[table["role"] == "distilbert_ref", "has_accuracy"].iloc[0])


def _write_fake_results(tmp_path: Path) -> Path:
    results = tmp_path / "results"
    figs = tmp_path / "figures"
    results.mkdir()
    figs.mkdir()

    pd.DataFrame(
        [
            {
                "role": "teacher",
                "total_params": 109483778,
                "disk_size_mb": 438.0,
                "latency_bs1_median_ms": 47.0,
                "test_accuracy": 0.932,
            },
            {
                "role": "hard_student",
                "total_params": 11171074,
                "disk_size_mb": 45.0,
                "latency_bs1_median_ms": 3.0,
                "test_accuracy": 0.858,
            },
            {
                "role": "kd_student",
                "total_params": 11171074,
                "disk_size_mb": 45.0,
                "latency_bs1_median_ms": 3.0,
                "test_accuracy": 0.859,
            },
            {
                "role": "distilbert_ref",
                "total_params": 66955010,
                "disk_size_mb": 268.0,
                "latency_bs1_median_ms": 23.0,
            },
        ]
    ).to_csv(results / "efficiency.csv", index=False)

    pd.DataFrame(
        [
            {"temperature": 1.0, "alpha": 0.3, "val_accuracy": 0.94, "test_accuracy": 0.85},
            {"temperature": 1.0, "alpha": 0.5, "val_accuracy": 0.941, "test_accuracy": 0.851},
            {"temperature": 2.0, "alpha": 0.3, "val_accuracy": 0.942, "test_accuracy": 0.852},
            {"temperature": 2.0, "alpha": 0.5, "val_accuracy": 0.945, "test_accuracy": 0.853},
        ]
    ).to_csv(results / "kd_sweep_seed0.csv", index=False)

    pd.DataFrame(
        [
            {
                "label_fraction": 0.01,
                "mode": "hard",
                "n_seeds": 3,
                "test_accuracy_mean": 0.72,
                "test_accuracy_std": 0.02,
            },
            {
                "label_fraction": 0.01,
                "mode": "kd",
                "n_seeds": 3,
                "test_accuracy_mean": 0.73,
                "test_accuracy_std": 0.01,
            },
            {
                "label_fraction": 1.0,
                "mode": "hard",
                "n_seeds": 3,
                "test_accuracy_mean": 0.85,
                "test_accuracy_std": 0.007,
            },
            {
                "label_fraction": 1.0,
                "mode": "kd",
                "n_seeds": 3,
                "test_accuracy_mean": 0.86,
                "test_accuracy_std": 0.005,
            },
        ]
    ).to_csv(results / "scarcity_comparison.csv", index=False)

    pd.DataFrame(
        [
            {"mode": "hard", "seed": 0, "test_accuracy": 0.850},
            {"mode": "hard", "seed": 1, "test_accuracy": 0.860},
            {"mode": "hard", "seed": 2, "test_accuracy": 0.855},
        ]
    ).to_csv(results / "student_hard_metrics.csv", index=False)

    pd.DataFrame(
        [
            {"mode": "kd", "seed": 0, "temperature": 2.0, "alpha": 0.5, "test_accuracy": 0.852},
            {"mode": "kd", "seed": 1, "temperature": 2.0, "alpha": 0.5, "test_accuracy": 0.863},
            {"mode": "kd", "seed": 2, "temperature": 2.0, "alpha": 0.5, "test_accuracy": 0.857},
        ]
    ).to_csv(results / "student_kd_T2p0_a0p5_metrics.csv", index=False)

    with open(results / "kd_best_config.json", "w", encoding="utf-8") as f:
        json.dump({"temperature": 2.0, "alpha": 0.5}, f)

    return results


def test_generate_all_figures_writes_f1_to_f5(tmp_path: Path):
    results = _write_fake_results(tmp_path)
    figures = tmp_path / "figures"
    saved = generate_all_figures(results, figures)

    assert set(saved) == {"F1", "F2", "F3", "F4", "F5"}
    for key, path in saved.items():
        assert path.is_file(), f"{key} missing: {path}"
        assert path.stat().st_size > 1000

    # DistilBERT must not invent accuracy in F1 data table
    f1_data = pd.read_csv(results / "f1_accuracy_latency_data.csv")
    distil = f1_data[f1_data["role"] == "distilbert_ref"].iloc[0]
    assert not bool(distil["has_accuracy"])

    # F5 CI table has paired n=3
    f5 = pd.read_csv(results / "f5_kd_improvement_ci_data.csv")
    assert int(f5.iloc[0]["n_seeds"]) == 3
    assert abs(float(f5.iloc[0]["delta_mean"]) - ((0.002 + 0.003 + 0.002) / 3)) < 1e-12


def test_heatmap_and_efficiency_plot_smoke(tmp_path: Path):
    sweep = pd.DataFrame(
        {
            "temperature": [1.0, 1.0, 2.0, 2.0],
            "alpha": [0.3, 0.5, 0.3, 0.5],
            "val_accuracy": [0.94, 0.941, 0.942, 0.945],
        }
    )
    out = plot_t_alpha_heatmap(sweep, tmp_path / "heat.png")
    assert out.is_file()

    eff = prepare_efficiency_bar_table(
        pd.DataFrame(
            [
                {
                    "role": "teacher",
                    "total_params": 1e8,
                    "disk_size_mb": 400.0,
                    "latency_bs1_median_ms": 50.0,
                },
                {
                    "role": "hard_student",
                    "total_params": 1e7,
                    "disk_size_mb": 40.0,
                    "latency_bs1_median_ms": 3.0,
                },
            ]
        )
    )
    out4 = plot_model_efficiency(eff, tmp_path / "eff.png")
    assert out4.is_file()
