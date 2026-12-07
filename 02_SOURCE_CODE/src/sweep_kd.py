"""
M4: Logit-distillation hyperparameter sweep + best multi-seed run.

What this script does:
1. Sweep T × alpha with seed 0 (validation accuracy only for selection).
2. Save a CSV of all sweep rows.
3. Plot a T-vs-alpha heatmap of validation accuracy.
4. Pick the best (T, alpha) by validation accuracy — never by test.
5. Train that best setting with seeds 0, 1, 2.
6. Make sure matching hard-label baselines exist for those seeds.
7. Run a McNemar test (KD vs hard) on test predictions.
8. Save a short results JSON + CSV summary.

Example (Colab T4):

    python src/sweep_kd.py --config configs/student.yaml

Optional extras toward softer labels (does NOT use test to choose):

    python src/sweep_kd.py --config configs/student.yaml --extra_T 12,16
"""

from __future__ import annotations

import argparse
import json
import sys
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import prepare_sst2_datasets  # noqa: E402
from metrics import mcnemar_kd_vs_hard, summarize_seed_metrics  # noqa: E402
from plots import plot_seed_bar_comparison, plot_t_alpha_heatmap  # noqa: E402
from train_student import (  # noqa: E402
    load_config,
    resolve_path,
    run_tag,
    train_one_student,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_float_list(text: Optional[str], default: Sequence[float]) -> List[float]:
    """Parse '1,2,4' → [1.0, 2.0, 4.0]."""
    if text is None or str(text).strip() == "":
        return [float(x) for x in default]
    return [float(x.strip()) for x in str(text).split(",") if x.strip() != ""]


def parse_int_list(text: Optional[str], default: Sequence[int]) -> List[int]:
    if text is None or str(text).strip() == "":
        return [int(x) for x in default]
    return [int(x.strip()) for x in str(text).split(",") if x.strip() != ""]


def pred_paths(results_dir: Path, tag: str, seed: int, split: str) -> Tuple[Path, Path]:
    """Paths to saved predictions / labels from train_student.py."""
    prefix = f"student_{tag}_seed{seed}"
    return (
        results_dir / f"{prefix}_{split}_preds.npy",
        results_dir / f"{prefix}_{split}_labels.npy",
    )


def metrics_csv_path(results_dir: Path, tag: str) -> Path:
    return results_dir / f"student_{tag}_metrics.csv"


def load_existing_summary_row(
    results_dir: Path,
    tag: str,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """
    If this seed was already trained, reuse its metrics row (skip retrain).

    Useful when Colab disconnects mid-sweep.
    """
    path = metrics_csv_path(results_dir, tag)
    preds, labels = pred_paths(results_dir, tag, seed, "validation")
    if not (path.exists() and preds.exists() and labels.exists()):
        return None
    df = pd.read_csv(path)
    rows = df[(df["seed"] == seed)]
    if rows.empty:
        return None
    row = rows.iloc[-1].to_dict()
    print(f"Skipping retrain (found existing): tag={tag}, seed={seed}")
    return row


def ensure_run(
    *,
    config: Dict[str, Any],
    seed: int,
    use_kd: bool,
    temperature: float,
    alpha: float,
    tokenized_splits,
    tokenizer,
    data_collator,
    skip_existing: bool,
) -> Dict[str, Any]:
    """Train one student run, or reload metrics if already saved."""
    results_dir = resolve_path(config["results_dir"])
    tag = run_tag(use_kd, temperature, alpha)
    if skip_existing:
        existing = load_existing_summary_row(results_dir, tag, seed)
        if existing is not None:
            return existing

    summary = train_one_student(
        config=config,
        seed=seed,
        use_kd=use_kd,
        temperature=temperature,
        alpha=alpha,
        tokenized_splits=tokenized_splits,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    # Append to the shared metrics CSV (same behavior as train_student.main)
    out_csv = metrics_csv_path(results_dir, tag)
    df_new = pd.DataFrame([summary])
    if out_csv.exists():
        df = pd.concat([pd.read_csv(out_csv), df_new], ignore_index=True)
    else:
        df = df_new
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return summary


def select_best_by_validation(sweep_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Choose the best (T, alpha) using validation accuracy ONLY.

    Test accuracy is recorded for the report but never used here.
    """
    if "val_accuracy" not in sweep_df.columns:
        raise ValueError("sweep_df must contain val_accuracy")
    best_idx = sweep_df["val_accuracy"].idxmax()
    best = sweep_df.loc[best_idx].to_dict()
    print("\n=== Best config by VALIDATION accuracy (test NOT used) ===")
    print(
        f"  T={best['temperature']}, alpha={best['alpha']}, "
        f"val_accuracy={best['val_accuracy']:.4f} "
        f"(test={best.get('test_accuracy', float('nan')):.4f} recorded only)"
    )
    return best


def run_mcnemar_for_seeds(
    results_dir: Path,
    kd_tag: str,
    hard_tag: str,
    seeds: Sequence[int],
) -> pd.DataFrame:
    """McNemar on test predictions for each seed, plus a pooled version."""
    rows: List[Dict[str, Any]] = []

    # Per-seed tests
    for seed in seeds:
        kd_preds_path, kd_labels_path = pred_paths(results_dir, kd_tag, seed, "test")
        hard_preds_path, hard_labels_path = pred_paths(results_dir, hard_tag, seed, "test")
        for p in (kd_preds_path, kd_labels_path, hard_preds_path, hard_labels_path):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing prediction file for McNemar: {p}\n"
                    "Train hard-label and KD for this seed first."
                )

        kd_preds = np.load(kd_preds_path)
        hard_preds = np.load(hard_preds_path)
        labels = np.load(kd_labels_path)
        hard_labels = np.load(hard_labels_path)
        if not np.array_equal(labels, hard_labels):
            raise ValueError(f"Label mismatch between KD and hard for seed {seed}")

        stats = mcnemar_kd_vs_hard(kd_preds, hard_preds, labels, exact=True)
        rows.append(
            {
                "scope": f"seed_{seed}",
                "seed": seed,
                "kd_accuracy": stats["kd_accuracy"],
                "hard_accuracy": stats["hard_accuracy"],
                "kd_only_correct": stats["kd_only_correct"],
                "hard_only_correct": stats["hard_only_correct"],
                "n_discordant": stats["n_discordant"],
                "pvalue": stats["pvalue"],
                "significant_0_05": stats["significant_0_05"],
            }
        )
        print(
            f"McNemar seed {seed}: p={stats['pvalue']:.4g}, "
            f"KD-only={stats['kd_only_correct']}, "
            f"hard-only={stats['hard_only_correct']}"
        )

    # Pooled over all seeds (concatenate predictions)
    all_kd, all_hard, all_y = [], [], []
    for seed in seeds:
        kd_preds_path, kd_labels_path = pred_paths(results_dir, kd_tag, seed, "test")
        hard_preds_path, _ = pred_paths(results_dir, hard_tag, seed, "test")
        all_kd.append(np.load(kd_preds_path))
        all_hard.append(np.load(hard_preds_path))
        all_y.append(np.load(kd_labels_path))
    pooled = mcnemar_kd_vs_hard(
        np.concatenate(all_kd),
        np.concatenate(all_hard),
        np.concatenate(all_y),
        exact=True,
    )
    rows.append(
        {
            "scope": "pooled_all_seeds",
            "seed": -1,
            "kd_accuracy": pooled["kd_accuracy"],
            "hard_accuracy": pooled["hard_accuracy"],
            "kd_only_correct": pooled["kd_only_correct"],
            "hard_only_correct": pooled["hard_only_correct"],
            "n_discordant": pooled["n_discordant"],
            "pvalue": pooled["pvalue"],
            "significant_0_05": pooled["significant_0_05"],
        }
    )
    print(
        f"McNemar pooled: p={pooled['pvalue']:.4g}, "
        f"KD-only={pooled['kd_only_correct']}, "
        f"hard-only={pooled['hard_only_correct']}"
    )
    return pd.DataFrame(rows)


def explain_results(
    best: Dict[str, Any],
    kd_summary: Dict[str, float],
    hard_summary: Dict[str, float],
    mcnemar_df: pd.DataFrame,
) -> str:
    """Write a short plain-language explanation for the report."""
    pooled = mcnemar_df[mcnemar_df["scope"] == "pooled_all_seeds"].iloc[0]
    kd_mean = kd_summary["test_accuracy_mean"]
    hard_mean = hard_summary["test_accuracy_mean"]
    delta = kd_mean - hard_mean

    lines = [
        "M4 result explanation",
        "=====================",
        f"Best (T, alpha) chosen by VALIDATION accuracy only: "
        f"T={best['temperature']}, alpha={best['alpha']} "
        f"(val={best['val_accuracy']:.4f}).",
        "Test accuracy was NOT used to choose hyperparameters.",
        "",
        f"Hard-label test accuracy: "
        f"{hard_mean:.4f} ± {hard_summary['test_accuracy_std']:.4f}",
        f"KD test accuracy:         "
        f"{kd_mean:.4f} ± {kd_summary['test_accuracy_std']:.4f}",
        f"KD − hard difference:     {delta:+.4f}",
        "",
        f"McNemar pooled p-value: {pooled['pvalue']:.6g}",
        f"Significant at 0.05? {bool(pooled['significant_0_05'])}",
        f"Examples only KD correct: {int(pooled['kd_only_correct'])}",
        f"Examples only hard correct: {int(pooled['hard_only_correct'])}",
        "",
    ]
    if delta > 0.005 and pooled["significant_0_05"]:
        lines.append(
            "Interpretation: KD beats hard-label by a small but statistically "
            "significant margin on the paired test predictions."
        )
    elif delta > 0:
        lines.append(
            "Interpretation: KD is slightly higher on average, but the paired "
            "McNemar test does not show a clear significant difference."
        )
    elif abs(delta) <= 0.005:
        lines.append(
            "Interpretation: KD and hard-label are essentially tied on test. "
            "That is a valid finding for this student/data setup."
        )
    else:
        lines.append(
            "Interpretation: KD did not beat hard-label on test for this setup. "
            "Soft labels may be too confident, or the student may already be "
            "saturated on SST-2 with full labels."
        )

    lines.extend(
        [
            "",
            "Note on validation vs test gap:",
            "Validation is carved from the official train split (short sentences).",
            "Test is the GLUE SST-2 validation set (longer sentences).",
            "High val and lower test usually means distribution shift, not leakage.",
            "",
            "About reaching ~90% test accuracy:",
            "The 4-layer student (~11M params) often lands in the mid-80s on this",
            "test split. Extra temperatures can help a little by softening teacher",
            "labels, but 90%+ is not guaranteed and may be above this student's capacity.",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_sweep(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    results_dir = resolve_path(config["results_dir"])
    figures_dir = resolve_path(args.figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    temps = parse_float_list(args.T_list, config.get("sweep_T", [1, 2, 4, 8]))
    alphas = parse_float_list(args.alpha_list, config.get("sweep_alpha", [0.3, 0.5, 0.7]))
    if args.extra_T:
        extras = parse_float_list(args.extra_T, [])
        for t in extras:
            if t not in temps:
                temps.append(t)
    seeds_final = parse_int_list(args.seeds, config.get("seeds", [0, 1, 2]))
    sweep_seed = int(args.sweep_seed)

    print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    print(f"Sweep T values: {temps}")
    print(f"Sweep alpha values: {alphas}")
    print(f"Sweep seed: {sweep_seed}")
    print(f"Final seeds for best config: {seeds_final}")
    print("Selection rule: maximize VALIDATION accuracy (never test).")

    # Load data once (same fixed M1 splits)
    print("\n=== Loading M1 data ===")
    _text, tokenized_splits, tokenizer, data_collator, _report = prepare_sst2_datasets(
        seed=int(config.get("data_seed", 42)),
        val_size=int(config.get("val_size", 5000)),
        max_length=int(config["max_length"]),
        tokenizer_name=str(config.get("tokenizer_name", "bert-base-uncased")),
    )

    # ------------------------------------------------------------------
    # 1) Sweep
    # ------------------------------------------------------------------
    print("\n=== Stage 1: T × alpha sweep (seed 0) ===")
    sweep_rows: List[Dict[str, Any]] = []
    pairs = list(product(temps, alphas))
    for i, (T, alpha) in enumerate(pairs, start=1):
        print(f"\n--- Sweep {i}/{len(pairs)}: T={T}, alpha={alpha} ---")
        summary = ensure_run(
            config=config,
            seed=sweep_seed,
            use_kd=True,
            temperature=float(T),
            alpha=float(alpha),
            tokenized_splits=tokenized_splits,
            tokenizer=tokenizer,
            data_collator=data_collator,
            skip_existing=bool(args.skip_existing),
        )
        sweep_rows.append(
            {
                "temperature": float(T),
                "alpha": float(alpha),
                "seed": sweep_seed,
                "val_accuracy": float(summary["val_accuracy"]),
                "val_macro_f1": float(summary["val_macro_f1"]),
                "test_accuracy": float(summary["test_accuracy"]),
                "test_macro_f1": float(summary["test_macro_f1"]),
                "checkpoint": summary.get("checkpoint", ""),
            }
        )

    sweep_df = pd.DataFrame(sweep_rows)
    sweep_csv = results_dir / "kd_sweep_seed0.csv"
    sweep_df.to_csv(sweep_csv, index=False)
    print(f"\nSaved sweep table ({len(sweep_df)} rows) to {sweep_csv}")

    # ------------------------------------------------------------------
    # 2) Heatmap (validation accuracy)
    # ------------------------------------------------------------------
    heatmap_path = figures_dir / "kd_t_alpha_heatmap_val.png"
    plot_t_alpha_heatmap(
        sweep_df,
        heatmap_path,
        value_col="val_accuracy",
        title="KD validation accuracy (seed 0)",
    )

    # Also save a test heatmap for the report, clearly labeled as NOT used for selection
    heatmap_test_path = figures_dir / "kd_t_alpha_heatmap_test_NOT_USED_FOR_SELECTION.png"
    plot_t_alpha_heatmap(
        sweep_df,
        heatmap_test_path,
        value_col="test_accuracy",
        title="KD test accuracy (NOT used for selection)",
    )

    # ------------------------------------------------------------------
    # 3) Select best by validation only
    # ------------------------------------------------------------------
    best = select_best_by_validation(sweep_df)
    best_T = float(best["temperature"])
    best_alpha = float(best["alpha"])
    best_tag = run_tag(True, best_T, best_alpha)

    best_json = {
        "selection_metric": "val_accuracy",
        "selection_rule": "argmax over sweep rows; test never used",
        "temperature": best_T,
        "alpha": best_alpha,
        "sweep_seed": sweep_seed,
        "val_accuracy": float(best["val_accuracy"]),
        "test_accuracy_recorded_only": float(best["test_accuracy"]),
        "n_sweep_configs": int(len(sweep_df)),
        "sweep_csv": str(sweep_csv),
        "heatmap_val": str(heatmap_path),
    }
    best_path = results_dir / "kd_best_config.json"
    with open(best_path, "w", encoding="utf-8") as f:
        json.dump(best_json, f, indent=2)
    print(f"Saved best config to {best_path}")

    # ------------------------------------------------------------------
    # 4) Hard-label baselines for the same final seeds
    # ------------------------------------------------------------------
    print("\n=== Stage 2: hard-label baselines for comparison seeds ===")
    hard_rows: List[Dict[str, Any]] = []
    for seed in seeds_final:
        row = ensure_run(
            config=config,
            seed=int(seed),
            use_kd=False,
            temperature=best_T,   # ignored in hard mode
            alpha=best_alpha,     # ignored in hard mode
            tokenized_splits=tokenized_splits,
            tokenizer=tokenizer,
            data_collator=data_collator,
            skip_existing=bool(args.skip_existing),
        )
        hard_rows.append(row)
    hard_summary = summarize_seed_metrics(hard_rows)

    # ------------------------------------------------------------------
    # 5) Best KD with seeds 0,1,2
    # ------------------------------------------------------------------
    print(f"\n=== Stage 3: best KD (T={best_T}, alpha={best_alpha}) with seeds {seeds_final} ===")
    kd_rows: List[Dict[str, Any]] = []
    for seed in seeds_final:
        row = ensure_run(
            config=config,
            seed=int(seed),
            use_kd=True,
            temperature=best_T,
            alpha=best_alpha,
            tokenized_splits=tokenized_splits,
            tokenizer=tokenizer,
            data_collator=data_collator,
            skip_existing=bool(args.skip_existing),
        )
        kd_rows.append(row)
    kd_summary = summarize_seed_metrics(kd_rows)

    final_compare = pd.DataFrame(
        [
            {
                "mode": "hard",
                "temperature": "",
                "alpha": "",
                **hard_summary,
            },
            {
                "mode": "kd",
                "temperature": best_T,
                "alpha": best_alpha,
                **kd_summary,
            },
        ]
    )
    compare_csv = results_dir / "kd_vs_hard_seed_summary.csv"
    final_compare.to_csv(compare_csv, index=False)
    print(f"Saved seed summary to {compare_csv}")

    bar_path = figures_dir / "kd_vs_hard_test_accuracy.png"
    plot_seed_bar_comparison(
        hard_mean=hard_summary["test_accuracy_mean"],
        hard_std=hard_summary["test_accuracy_std"],
        kd_mean=kd_summary["test_accuracy_mean"],
        kd_std=kd_summary["test_accuracy_std"],
        out_path=bar_path,
    )

    # ------------------------------------------------------------------
    # 6) McNemar significance
    # ------------------------------------------------------------------
    print("\n=== Stage 4: McNemar (KD vs hard) on test predictions ===")
    mcnemar_df = run_mcnemar_for_seeds(
        results_dir=results_dir,
        kd_tag=best_tag,
        hard_tag="hard",
        seeds=seeds_final,
    )
    mcnemar_csv = results_dir / "kd_vs_hard_mcnemar.csv"
    mcnemar_df.to_csv(mcnemar_csv, index=False)
    print(f"Saved McNemar table to {mcnemar_csv}")

    # ------------------------------------------------------------------
    # 7) Explanation
    # ------------------------------------------------------------------
    explanation = explain_results(best, kd_summary, hard_summary, mcnemar_df)
    explain_path = results_dir / "kd_m4_explanation.txt"
    explain_path.write_text(explanation + "\n", encoding="utf-8")
    print("\n" + explanation)
    print(f"\nSaved explanation to {explain_path}")

    master = {
        "best_config": best_json,
        "hard_summary": hard_summary,
        "kd_summary": kd_summary,
        "mcnemar_csv": str(mcnemar_csv),
        "sweep_csv": str(sweep_csv),
        "compare_csv": str(compare_csv),
        "explanation": str(explain_path),
    }
    master_path = results_dir / "kd_m4_master.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"Saved master summary to {master_path}")
    print("\nM4 sweep pipeline finished.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M4 KD sweep: choose T/alpha on validation, then 3-seed + McNemar."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "student.yaml"),
    )
    parser.add_argument(
        "--T_list",
        type=str,
        default=None,
        help="Comma-separated temperatures, e.g. 1,2,4,8",
    )
    parser.add_argument(
        "--alpha_list",
        type=str,
        default=None,
        help="Comma-separated alphas, e.g. 0.3,0.5,0.7",
    )
    parser.add_argument(
        "--extra_T",
        type=str,
        default=None,
        help="Optional extra temperatures to append, e.g. 12,16 (still selected by val).",
    )
    parser.add_argument(
        "--sweep_seed",
        type=int,
        default=0,
        help="Seed used for the initial T/alpha sweep (default 0).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Seeds for the final best-config runs, e.g. 0,1,2",
    )
    parser.add_argument(
        "--figures_dir",
        type=str,
        default=str(PROJECT_ROOT / "outputs" / "figures"),
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Reuse finished runs if metrics+preds already exist (Colab-friendly).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_sweep(parse_args())
