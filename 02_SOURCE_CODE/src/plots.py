"""
Plot helpers for the distillation report (M4 / M6 / M7).

Final figures (blueprint Section 6):
  F1 — Accuracy vs CPU latency (log x-axis)
  F2 — Temperature × alpha validation heatmap
  F3 — Label scarcity curve (hard vs KD, error bars)
  F4 — Model efficiency (params, size, latency)
  F5 — KD − hard accuracy gap with 95% confidence intervals

All plots read saved experiment CSVs. Missing values stay blank —
nothing is invented.

Run all figures:

    python src/plots.py --all
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
DEFAULT_DPI = 200


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _ensure_parent(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _save_fig(fig: plt.Figure, out_path: Path, dpi: int = DEFAULT_DPI) -> Path:
    out_path = _ensure_parent(out_path)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure to {out_path}")
    return out_path


def dedupe_seed_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per seed (last wins) — Colab resumes can append duplicates."""
    if "seed" not in df.columns:
        return df.copy()
    return df.drop_duplicates(subset=["seed"], keep="last").sort_values("seed")


def mean_ci_95(values: Sequence[float]) -> Dict[str, float]:
    """
    Mean and 95% CI half-width using the Student-t distribution.

    CI = mean ± t_{n-1, 0.975} * (s / sqrt(n))
    With n=1, CI half-width is 0 (cannot estimate uncertainty).
    """
    arr = np.asarray(list(values), dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    n = int(len(arr))
    if n == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci95_half": float("nan"),
            "n": 0,
        }
    mean = float(arr.mean())
    if n == 1:
        return {"mean": mean, "std": 0.0, "ci95_half": 0.0, "n": 1}

    std = float(arr.std(ddof=1))
    # Student-t critical value (two-sided 95%)
    try:
        from scipy import stats

        t_crit = float(stats.t.ppf(0.975, df=n - 1))
    except Exception:
        # Tiny fallback table for common seed counts if scipy is unavailable
        t_table = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}
        t_crit = float(t_table.get(n, 1.96))

    ci_half = t_crit * std / np.sqrt(n)
    return {"mean": mean, "std": std, "ci95_half": float(ci_half), "n": n}


def load_best_kd_tag(results_dir: Path) -> str:
    """Match train_student.run_tag naming, e.g. kd_T2p0_a0p5."""
    best_path = Path(results_dir) / "kd_best_config.json"
    if best_path.is_file():
        with open(best_path, "r", encoding="utf-8") as f:
            best = json.load(f)
        t = float(best["temperature"])
        a = float(best["alpha"])
    else:
        t, a = 2.0, 0.5
    t_str = str(t).replace(".", "p")
    a_str = str(a).replace(".", "p")
    return f"kd_T{t_str}_a{a_str}"


# ---------------------------------------------------------------------------
# Existing M4 helpers (kept for sweep_kd.py)
# ---------------------------------------------------------------------------


def plot_t_alpha_heatmap(
    sweep_df: pd.DataFrame,
    out_path: Union[str, Path],
    value_col: str = "val_accuracy",
    title: Optional[str] = None,
) -> Path:
    """
    Draw a heatmap of validation accuracy for each (T, alpha) pair.

    Expects columns: temperature, alpha, and value_col (default val_accuracy).
    Selection for the project must use validation only — never test.
    """
    required = {"temperature", "alpha", value_col}
    missing = required - set(sweep_df.columns)
    if missing:
        raise ValueError(f"sweep_df missing columns: {sorted(missing)}")

    pivot = (
        sweep_df.pivot_table(
            index="alpha",
            columns="temperature",
            values=value_col,
            aggfunc="mean",
        )
        .sort_index(ascending=False)  # larger alpha on top
        .sort_index(axis=1)  # larger T to the right
    )

    fig, ax = plt.subplots(figsize=(1.5 * max(4, pivot.shape[1]), 3.8))
    data = pivot.to_numpy(dtype=np.float64)

    im = ax.imshow(data, aspect="auto", cmap="viridis")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    label = {
        "val_accuracy": "Validation accuracy",
        "test_accuracy": "Test accuracy (NOT used for selection)",
    }.get(value_col, value_col)
    cbar.set_label(label)

    ax.set_xticks(np.arange(pivot.shape[1]))
    ax.set_yticks(np.arange(pivot.shape[0]))
    ax.set_xticklabels([str(c) for c in pivot.columns])
    ax.set_yticklabels([str(i) for i in pivot.index])
    ax.set_xlabel("Temperature T")
    ax.set_ylabel("Alpha (hard-label weight)")
    ax.set_title(
        title
        or f"F2: KD temperature × alpha heatmap ({label.lower()})"
    )

    # Annotate each cell
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = data[i, j]
            text = "n/a" if np.isnan(val) else f"{val:.3f}"
            ax.text(j, i, text, ha="center", va="center", color="white", fontsize=9)

    n_configs = int(np.sum(~np.isnan(data)))
    ax.text(
        0.0,
        -0.18,
        f"{n_configs} KD configurations from saved sweep (validation only).",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )

    return _save_fig(fig, Path(out_path))


def plot_seed_bar_comparison(
    hard_mean: float,
    hard_std: float,
    kd_mean: float,
    kd_std: float,
    out_path: Union[str, Path],
    labels: Sequence[str] = ("hard-label", "KD"),
) -> Path:
    """Simple mean±std bar chart for hard vs KD test accuracy."""
    means = [hard_mean, kd_mean]
    stds = [hard_std, kd_std]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(x, means, yerr=stds, capsize=6, color=["#4C78A8", "#F58518"])
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels))
    ax.set_ylabel("Test accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Hard-label vs KD (mean ± std over seeds)")
    for i, (m, s) in enumerate(zip(means, stds)):
        ax.text(i, m + s + 0.01, f"{m:.3f}±{s:.3f}", ha="center", fontsize=9)

    return _save_fig(fig, Path(out_path))


# ---------------------------------------------------------------------------
# F3 — Label scarcity (existing helpers, polished)
# ---------------------------------------------------------------------------


def prepare_scarcity_plot_table(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a clean hard/KD table for the scarcity graph.

    Expects scarcity_comparison.csv columns from run_scarcity.py:
      label_fraction, mode, test_accuracy_mean, test_accuracy_std, ...
    """
    required = {"label_fraction", "mode", "test_accuracy_mean", "test_accuracy_std"}
    missing = required - set(comparison_df.columns)
    if missing:
        raise ValueError(f"comparison_df missing columns: {sorted(missing)}")

    df = comparison_df.copy()
    df = df[df["mode"].isin(["hard", "kd"])].copy()
    if df.empty:
        raise ValueError("No hard/kd rows found in scarcity comparison table.")

    df["label_percent"] = (df["label_fraction"].astype(float) * 100.0).round(0).astype(int)
    df = df.sort_values(["label_percent", "mode"]).reset_index(drop=True)

    cols = [
        "label_fraction",
        "label_percent",
        "mode",
        "n_seeds",
        "n_train_used",
        "test_accuracy_mean",
        "test_accuracy_std",
        "val_accuracy_mean",
        "val_accuracy_std",
    ]
    keep = [c for c in cols if c in df.columns]
    return df[keep]


def plot_scarcity_curve(
    comparison_df: pd.DataFrame,
    out_path: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """
    F3: test accuracy vs % labelled training data.

    - X-axis: percentage of labelled training data (1%, 10%, 100%)
    - Y-axis: test accuracy
    - Two lines: hard-label and KD
    - Points = mean over seeds; error bars = standard deviation
    """
    plot_df = prepare_scarcity_plot_table(comparison_df)

    fig, ax = plt.subplots(figsize=(7.0, 4.8))

    styles = {
        "hard": {
            "label": "Hard-label",
            "color": "#4C78A8",
            "marker": "o",
        },
        "kd": {
            "label": "Knowledge distillation (KD)",
            "color": "#F58518",
            "marker": "s",
        },
    }

    for mode, style in styles.items():
        block = plot_df[plot_df["mode"] == mode].sort_values("label_percent")
        if block.empty:
            continue
        x = block["label_percent"].to_numpy(dtype=np.float64)
        y = block["test_accuracy_mean"].to_numpy(dtype=np.float64)
        yerr = block["test_accuracy_std"].to_numpy(dtype=np.float64)
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            markersize=7,
            linewidth=2,
            capsize=5,
            capthick=1.5,
        )

    ax.set_xscale("log")
    ax.set_xticks([1, 10, 100])
    ax.set_xticklabels(["1%", "10%", "100%"])
    ax.set_xlabel("Percentage of labelled training data")
    ax.set_ylabel("Test accuracy")
    ax.set_title(
        title or "F3: Label scarcity — hard-label vs knowledge distillation"
    )
    ax.set_ylim(0.65, 0.95)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    return _save_fig(fig, Path(out_path))


def save_scarcity_plot_csv(
    comparison_df: pd.DataFrame,
    out_path: Union[str, Path],
) -> Path:
    """Save the numerical table used by the scarcity graph."""
    table = prepare_scarcity_plot_table(comparison_df)
    out_path = _ensure_parent(Path(out_path))
    table.to_csv(out_path, index=False)
    print(f"Saved scarcity plot CSV to {out_path}")
    return out_path


def generate_scarcity_figure_from_csv(
    comparison_csv: Union[str, Path],
    figure_path: Union[str, Path],
    plot_csv_path: Optional[Union[str, Path]] = None,
) -> tuple[Path, Path]:
    """Load scarcity_comparison.csv and write the F3 figure + plot CSV."""
    comparison_csv = Path(comparison_csv)
    df = pd.read_csv(comparison_csv)
    if plot_csv_path is None:
        plot_csv_path = comparison_csv.with_name("scarcity_plot_data.csv")
    csv_out = save_scarcity_plot_csv(df, plot_csv_path)
    fig_out = plot_scarcity_curve(df, figure_path)
    return fig_out, csv_out


# ---------------------------------------------------------------------------
# F1 — Accuracy vs CPU latency
# ---------------------------------------------------------------------------


def prepare_accuracy_latency_table(
    efficiency_df: pd.DataFrame,
    master_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Join efficiency (latency) with quality (accuracy).

    DistilBERT has latency but no SST-2 accuracy in this project — it is
    excluded from the scatter (not invented).
    """
    if efficiency_df.empty:
        raise ValueError("efficiency_df is empty")

    # Prefer master_table means when available (multi-seed); else efficiency CSV.
    acc_by_role: Dict[str, float] = {}
    if master_df is not None and not master_df.empty:
        role_map = {
            "teacher": "teacher",
            "hard_student": "hard_student",
            "kd_student_logit": "kd_student",
            "kd_student": "kd_student",
        }
        for _, row in master_df.iterrows():
            role = str(row.get("role", ""))
            mapped = role_map.get(role)
            if mapped is None:
                continue
            acc = row.get("test_accuracy_mean")
            if pd.notna(acc):
                acc_by_role[mapped] = float(acc)

    rows: List[Dict[str, Any]] = []
    display = {
        "teacher": "Teacher (BERT-base)",
        "hard_student": "Hard-label student",
        "kd_student": "KD student (logit)",
        "distilbert_ref": "DistilBERT (ref)",
    }
    for _, eff in efficiency_df.iterrows():
        role = str(eff["role"])
        latency = eff.get("latency_bs1_median_ms")
        if pd.isna(latency):
            continue

        # Accuracy: master table first, then efficiency CSV column if present
        acc = acc_by_role.get(role)
        if acc is None and "test_accuracy" in eff and pd.notna(eff["test_accuracy"]):
            acc = float(eff["test_accuracy"])

        rows.append(
            {
                "role": role,
                "display_name": display.get(role, role),
                "latency_bs1_median_ms": float(latency),
                "test_accuracy": float(acc) if acc is not None else float("nan"),
                "has_accuracy": acc is not None and not np.isnan(acc),
                "total_params": (
                    int(eff["total_params"])
                    if "total_params" in eff and pd.notna(eff["total_params"])
                    else float("nan")
                ),
                "disk_size_mb": (
                    float(eff["disk_size_mb"])
                    if "disk_size_mb" in eff and pd.notna(eff["disk_size_mb"])
                    else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)


def plot_accuracy_vs_latency(
    plot_df: pd.DataFrame,
    out_path: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """
    F1: test accuracy vs median CPU latency (batch size 1), log x-axis.

    Only models with BOTH accuracy and latency are plotted.
    """
    df = plot_df[plot_df["has_accuracy"]].copy()
    if df.empty:
        raise ValueError("No models with both accuracy and latency to plot.")

    colors = {
        "teacher": "#4C78A8",
        "hard_student": "#54A24B",
        "kd_student": "#F58518",
        "distilbert_ref": "#B279A2",
    }
    markers = {
        "teacher": "D",
        "hard_student": "o",
        "kd_student": "s",
        "distilbert_ref": "^",
    }

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for _, row in df.iterrows():
        role = str(row["role"])
        ax.scatter(
            row["latency_bs1_median_ms"],
            row["test_accuracy"],
            s=110,
            color=colors.get(role, "#333333"),
            marker=markers.get(role, "o"),
            label=row["display_name"],
            zorder=3,
            edgecolors="black",
            linewidths=0.6,
        )
        ax.annotate(
            row["display_name"],
            (row["latency_bs1_median_ms"], row["test_accuracy"]),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8,
        )

    ax.set_xscale("log")
    ax.set_xlabel("CPU latency, batch size 1 (ms, log scale)")
    ax.set_ylabel("Test accuracy")
    ax.set_title(title or "F1: Accuracy vs CPU inference latency")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)

    skipped = plot_df[~plot_df["has_accuracy"]]
    if not skipped.empty:
        names = ", ".join(skipped["display_name"].tolist())
        ax.text(
            0.0,
            -0.16,
            f"Omitted (no SST-2 accuracy saved): {names}.",
            transform=ax.transAxes,
            fontsize=8,
            color="#444444",
        )

    return _save_fig(fig, Path(out_path))


# ---------------------------------------------------------------------------
# F4 — Model efficiency bars
# ---------------------------------------------------------------------------


def prepare_efficiency_bar_table(efficiency_df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep models that have size/params/latency for F4.

    DistilBERT is included here (efficiency-only is fine for this chart).
    Skipped optional models with no efficiency row are simply absent.
    """
    if efficiency_df.empty:
        raise ValueError("efficiency_df is empty")

    order = ["teacher", "distilbert_ref", "hard_student", "kd_student"]
    labels = {
        "teacher": "Teacher\nBERT-base",
        "distilbert_ref": "DistilBERT\n(reference)",
        "hard_student": "Hard-label\nstudent",
        "kd_student": "KD\nstudent",
    }
    rows = []
    for role in order:
        block = efficiency_df[efficiency_df["role"] == role]
        if block.empty:
            continue
        r = block.iloc[0]
        rows.append(
            {
                "role": role,
                "display_name": labels.get(role, role),
                "total_params_m": float(r["total_params"]) / 1e6,
                "disk_size_mb": float(r["disk_size_mb"]),
                "latency_bs1_median_ms": float(r["latency_bs1_median_ms"]),
            }
        )
    if not rows:
        raise ValueError("No efficiency rows available for F4.")
    return pd.DataFrame(rows)


def plot_model_efficiency(
    plot_df: pd.DataFrame,
    out_path: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """
    F4: three-panel bar chart — parameters (M), disk size (MB), latency (ms).
    """
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2))
    x = np.arange(len(plot_df))
    names = plot_df["display_name"].tolist()
    colors = ["#4C78A8", "#B279A2", "#54A24B", "#F58518"][: len(plot_df)]

    panels = [
        (
            "total_params_m",
            "Parameters (millions)",
            "Parameters",
        ),
        (
            "disk_size_mb",
            "Disk size (MB)",
            "Model size",
        ),
        (
            "latency_bs1_median_ms",
            "CPU latency bs=1 (ms)",
            "Latency",
        ),
    ]

    for ax, (col, ylabel, panel_title) in zip(axes, panels):
        vals = plot_df[col].to_numpy(dtype=np.float64)
        bars = ax.bar(x, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(panel_title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.suptitle(
        title or "F4: Model efficiency — parameters, size, and CPU latency",
        fontsize=12,
        y=1.02,
    )
    return _save_fig(fig, Path(out_path))


# ---------------------------------------------------------------------------
# F5 — KD − hard gap with 95% CI
# ---------------------------------------------------------------------------


def paired_kd_minus_hard(
    hard_df: pd.DataFrame,
    kd_df: pd.DataFrame,
    metric: str = "test_accuracy",
) -> pd.DataFrame:
    """
    Align hard and KD rows by seed and compute KD − hard differences.

    Returns one row per paired seed.
    """
    hard = dedupe_seed_rows(hard_df)
    kd = dedupe_seed_rows(kd_df)
    if "seed" not in hard.columns or "seed" not in kd.columns:
        raise ValueError("hard_df and kd_df must include a seed column")
    if metric not in hard.columns or metric not in kd.columns:
        raise ValueError(f"metric '{metric}' missing from hard/KD metrics")

    merged = hard[["seed", metric]].merge(
        kd[["seed", metric]],
        on="seed",
        suffixes=("_hard", "_kd"),
    )
    if merged.empty:
        raise ValueError("No overlapping seeds between hard and KD metrics.")

    merged["delta"] = merged[f"{metric}_kd"] - merged[f"{metric}_hard"]
    return merged.sort_values("seed").reset_index(drop=True)


def prepare_kd_improvement_table(
    results_dir: Path,
    hard_metrics_name: str = "student_hard_metrics.csv",
    kd_tag: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build KD−hard gaps used by F5.

    Always includes the full-data (100%) paired seed comparison when metrics
    exist. Also includes scarcity fractions when scarcity_all_runs.csv has
    paired seed rows. Never invents CIs without paired differences.
    """
    results_dir = Path(results_dir)
    rows: List[Dict[str, Any]] = []

    if kd_tag is None:
        kd_tag = load_best_kd_tag(results_dir)

    hard_path = results_dir / hard_metrics_name
    kd_path = results_dir / f"student_{kd_tag}_metrics.csv"

    if hard_path.is_file() and kd_path.is_file():
        hard = pd.read_csv(hard_path)
        kd = pd.read_csv(kd_path)
        paired = paired_kd_minus_hard(hard, kd, metric="test_accuracy")
        stats = mean_ci_95(paired["delta"].tolist())
        rows.append(
            {
                "condition": "100% labels (full data)",
                "label_fraction": 1.0,
                "label_percent": 100,
                "n_seeds": stats["n"],
                "delta_mean": stats["mean"],
                "delta_std": stats["std"],
                "ci95_half": stats["ci95_half"],
                "source": f"{hard_path.name} + {kd_path.name}",
            }
        )

    # Optional: scarcity paired diffs if all-runs CSV was saved
    scarcity_all = results_dir / "scarcity_all_runs.csv"
    if scarcity_all.is_file():
        all_runs = pd.read_csv(scarcity_all)
        for fraction in sorted(all_runs["label_fraction"].unique()):
            # Full data already covered above from dedicated metrics CSVs
            if abs(float(fraction) - 1.0) < 1e-9 and rows:
                continue
            block = all_runs[all_runs["label_fraction"] == fraction]
            hard_b = block[block["mode"] == "hard"][["seed", "test_accuracy"]].rename(
                columns={"test_accuracy": "test_accuracy"}
            )
            kd_b = block[block["mode"] == "kd"][["seed", "test_accuracy"]]
            if hard_b.empty or kd_b.empty:
                continue
            try:
                paired = paired_kd_minus_hard(hard_b, kd_b, metric="test_accuracy")
            except ValueError:
                continue
            stats = mean_ci_95(paired["delta"].tolist())
            pct = int(round(float(fraction) * 100))
            rows.append(
                {
                    "condition": f"{pct}% labels",
                    "label_fraction": float(fraction),
                    "label_percent": pct,
                    "n_seeds": stats["n"],
                    "delta_mean": stats["mean"],
                    "delta_std": stats["std"],
                    "ci95_half": stats["ci95_half"],
                    "source": scarcity_all.name,
                }
            )

    if not rows:
        raise FileNotFoundError(
            "Could not build KD−hard table: need student_hard_metrics.csv "
            f"and student_{kd_tag}_metrics.csv (or scarcity_all_runs.csv)."
        )

    out = pd.DataFrame(rows).sort_values("label_percent").reset_index(drop=True)
    return out


def plot_kd_improvement_ci(
    improvement_df: pd.DataFrame,
    out_path: Union[str, Path],
    title: Optional[str] = None,
) -> Path:
    """
    F5: KD − hard-label test-accuracy gap with 95% confidence intervals.
    """
    if improvement_df.empty:
        raise ValueError("improvement_df is empty")

    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    x = np.arange(len(improvement_df))
    means = improvement_df["delta_mean"].to_numpy(dtype=np.float64)
    cis = improvement_df["ci95_half"].to_numpy(dtype=np.float64)
    labels = improvement_df["condition"].tolist()

    ax.bar(
        x,
        means,
        yerr=cis,
        capsize=6,
        color="#F58518",
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 1.5},
    )
    ax.axhline(0.0, color="#333333", linewidth=1.0, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("KD − hard-label test accuracy")
    ax.set_title(
        title or "F5: KD improvement over hard-label (95% CI)"
    )
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    for i, (m, c, n) in enumerate(
        zip(means, cis, improvement_df["n_seeds"].tolist())
    ):
        ax.text(
            i,
            m + np.sign(m + 1e-12) * (c + 0.0008),
            f"{m:+.4f}\n±{c:.4f}\n(n={int(n)})",
            ha="center",
            va="bottom" if m >= 0 else "top",
            fontsize=8,
        )

    ax.text(
        0.0,
        -0.18,
        "Error bars: 95% Student-t CI over paired seeds (KD_acc − hard_acc).",
        transform=ax.transAxes,
        fontsize=8,
        color="#444444",
    )
    return _save_fig(fig, Path(out_path))


# ---------------------------------------------------------------------------
# Orchestrator — generate F1–F5 from saved results
# ---------------------------------------------------------------------------


def generate_all_figures(
    results_dir: Union[str, Path] = DEFAULT_RESULTS_DIR,
    figures_dir: Union[str, Path] = DEFAULT_FIGURES_DIR,
) -> Dict[str, Path]:
    """
    Build every required figure from saved CSVs.

    Returns a dict of figure id → saved PNG path for figures that were created.
    Skipped figures (missing inputs) are omitted, not fabricated.
    """
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: Dict[str, Path] = {}

    # ---- F1 ----
    eff_path = results_dir / "efficiency.csv"
    master_path = results_dir / "master_table.csv"
    if eff_path.is_file():
        eff = pd.read_csv(eff_path)
        master = pd.read_csv(master_path) if master_path.is_file() else None
        f1_table = prepare_accuracy_latency_table(eff, master)
        f1_table.to_csv(results_dir / "f1_accuracy_latency_data.csv", index=False)
        saved["F1"] = plot_accuracy_vs_latency(
            f1_table,
            figures_dir / "f1_accuracy_vs_latency.png",
        )
        # Friendly alias used in some docs
        plot_accuracy_vs_latency(
            f1_table,
            figures_dir / "accuracy_vs_latency.png",
        )
    else:
        print(f"SKIP F1: missing {eff_path}")

    # ---- F2 ----
    sweep_path = results_dir / "kd_sweep_seed0.csv"
    if sweep_path.is_file():
        sweep = pd.read_csv(sweep_path)
        saved["F2"] = plot_t_alpha_heatmap(
            sweep,
            figures_dir / "f2_t_alpha_heatmap.png",
            value_col="val_accuracy",
            title="F2: KD temperature × alpha — validation accuracy",
        )
        # Keep the M4 filename too
        plot_t_alpha_heatmap(
            sweep,
            figures_dir / "kd_t_alpha_heatmap_val.png",
            value_col="val_accuracy",
            title="F2: KD temperature × alpha — validation accuracy",
        )
    else:
        print(f"SKIP F2: missing {sweep_path}")

    # ---- F3 ----
    scarcity_path = results_dir / "scarcity_comparison.csv"
    if scarcity_path.is_file():
        scarcity = pd.read_csv(scarcity_path)
        save_scarcity_plot_csv(scarcity, results_dir / "scarcity_plot_data.csv")
        saved["F3"] = plot_scarcity_curve(
            scarcity,
            figures_dir / "f3_label_scarcity.png",
        )
        plot_scarcity_curve(
            scarcity,
            figures_dir / "scarcity_hard_vs_kd.png",
        )
    else:
        print(f"SKIP F3: missing {scarcity_path}")

    # ---- F4 ----
    if eff_path.is_file():
        eff = pd.read_csv(eff_path)
        f4_table = prepare_efficiency_bar_table(eff)
        f4_table.to_csv(results_dir / "f4_efficiency_plot_data.csv", index=False)
        saved["F4"] = plot_model_efficiency(
            f4_table,
            figures_dir / "f4_model_efficiency.png",
        )
    else:
        print(f"SKIP F4: missing {eff_path}")

    # ---- F5 ----
    try:
        f5_table = prepare_kd_improvement_table(results_dir)
        f5_table.to_csv(results_dir / "f5_kd_improvement_ci_data.csv", index=False)
        saved["F5"] = plot_kd_improvement_ci(
            f5_table,
            figures_dir / "f5_kd_improvement_ci.png",
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"SKIP F5: {exc}")

    print("\n=== Figures saved ===")
    for key, path in saved.items():
        print(f"  {key}: {path}")
    return saved


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Generate distillation report figures F1–F5."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate all available figures F1–F5 from saved results.",
    )
    parser.add_argument(
        "--scarcity",
        action="store_true",
        help="Generate only the F3 scarcity curve (legacy flag).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=str(DEFAULT_RESULTS_DIR),
        help="Folder with experiment CSVs.",
    )
    parser.add_argument(
        "--figures_dir",
        type=str,
        default=str(DEFAULT_FIGURES_DIR),
        help="Folder for PNG outputs.",
    )
    parser.add_argument(
        "--comparison_csv",
        type=str,
        default="",
        help="Optional override for scarcity_comparison.csv (with --scarcity).",
    )
    parser.add_argument(
        "--figure_out",
        type=str,
        default="",
        help="Optional override for scarcity PNG (with --scarcity).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Legacy: --scarcity alone only rebuilds F3 (with optional path overrides).
    if args.scarcity and not args.all:
        comparison = args.comparison_csv or str(
            Path(args.results_dir) / "scarcity_comparison.csv"
        )
        figure_out = args.figure_out or str(
            Path(args.figures_dir) / "scarcity_hard_vs_kd.png"
        )
        generate_scarcity_figure_from_csv(comparison, figure_out)
        return

    # Default / --all: build every figure that has saved inputs.
    generate_all_figures(args.results_dir, args.figures_dir)


if __name__ == "__main__":
    main()
