"""
M6: Label scarcity experiment (1% / 10% / 100%).

Research question (proposal RQ3 / H3):
    Does KD help more when labeled data is scarce?

Design (fair comparison):
1. Fractions: 0.01, 0.10, 1.00
2. Methods: hard-label vs logit KD
3. Seeds: 0, 1, 2
4. Total student runs: 3 × 2 × 3 = 18
5. Same student architecture for every run
6. Same selected KD hyperparameters (from M4 best, or student.yaml)
7. Same fixed train subset for hard AND KD at each fraction
8. Same full validation and test sets for evaluation
9. Teacher soft labels ALWAYS come from the teacher trained on the
   FULL training set (M2 logits). We do NOT retrain the teacher on
   the scarce subset.

Run on Google Colab T4 (training is slow on CPU):

    python src/run_scarcity.py --config configs/student.yaml

Resume after a disconnect:

    python src/run_scarcity.py --config configs/student.yaml --skip_existing

Outputs:
    outputs/results/scarcity_all_runs.csv
    outputs/results/scarcity_comparison.csv
    outputs/data/scarcity/train_indices_frac*.npy
    outputs/results/scarcity_experiment_notes.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import torch
import yaml

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import prepare_sst2_datasets  # noqa: E402
from plots import plot_scarcity_curve, save_scarcity_plot_csv  # noqa: E402
from train_student import (  # noqa: E402
    ALLOWED_LABEL_FRACTIONS,
    append_results_row,
    normalize_label_fraction,
    resolve_path,
    run_tag,
    train_one_student,
)


EXPERIMENT_NOTES = """
M6 Label Scarcity — experiment notes
====================================

Question
--------
Does knowledge distillation help more when only a small share of training
labels is available (1% and 10%) than when all labels are used (100%)?

What stays the same
-------------------
- Student architecture: google/bert_uncased_L-4_H-256_A-4
- Tokenizer / M1 validation + test splits (never subsetted)
- Training hyperparameters (epochs, LR, batch size, warmup, ...)
- KD hyperparameters T and alpha (selected on validation in M4; not retuned on test)
- For each label_fraction, hard-label and KD use the IDENTICAL train subset

What changes
------------
- label_fraction in {0.01, 0.10, 1.00}
- training method: hard-label vs KD
- random seed in {0, 1, 2} (model init / dropout only)

Critical teacher rule
---------------------
Teacher soft labels come from the teacher trained on the FULL training
dataset (saved M2 logits under outputs/logits/).

We do NOT train a new teacher on the scarce subset. The student simply
sees fewer training rows; those rows still carry soft labels from the
full-data teacher.

Why the subset is shared
------------------------
If hard-label and KD saw different random examples, any accuracy gap
could be caused by the data draw, not by distillation. Saving one index
file per fraction (outputs/data/scarcity/train_indices_frac*.npy) prevents
that confound.
""".strip()


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_best_kd_hyperparams(results_dir: Path, config: Dict[str, Any]) -> Dict[str, float]:
    """
    Prefer M4's saved best (T, alpha); fall back to student.yaml defaults.
    """
    best_path = results_dir / "kd_best_config.json"
    if best_path.is_file():
        with open(best_path, "r", encoding="utf-8") as f:
            best = json.load(f)
        temperature = float(best["temperature"])
        alpha = float(best["alpha"])
        print(f"Using M4 best KD hyperparams from {best_path}: T={temperature}, alpha={alpha}")
        return {"temperature": temperature, "alpha": alpha}

    temperature = float(config.get("temperature", 2.0))
    alpha = float(config.get("alpha", 0.5))
    print(
        f"No kd_best_config.json found — using config defaults: "
        f"T={temperature}, alpha={alpha}"
    )
    return {"temperature": temperature, "alpha": alpha}


def metrics_csv_path(results_dir: Path, tag: str) -> Path:
    return results_dir / f"student_{tag}_metrics.csv"


def load_existing_summary_row(
    results_dir: Path,
    tag: str,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """Reuse a finished scarcity run (helpful after Colab disconnects)."""
    path = metrics_csv_path(results_dir, tag)
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    rows = df[df["seed"] == seed]
    if rows.empty:
        return None
    # Also require that predictions exist so the run really finished
    prefix = f"student_{tag}_seed{seed}"
    preds = results_dir / f"{prefix}_test_preds.npy"
    labels = results_dir / f"{prefix}_test_labels.npy"
    if not (preds.is_file() and labels.is_file()):
        return None
    print(f"Skipping retrain (found existing): tag={tag}, seed={seed}")
    return rows.iloc[-1].to_dict()


def ensure_scarcity_run(
    *,
    config: Dict[str, Any],
    seed: int,
    use_kd: bool,
    temperature: float,
    alpha: float,
    label_fraction: float,
    tokenized_splits,
    tokenizer,
    data_collator,
    skip_existing: bool,
) -> Dict[str, Any]:
    """Train one scarcity cell, or reload metrics if already saved."""
    results_dir = resolve_path(config["results_dir"])
    tag = run_tag(use_kd, temperature, alpha, label_fraction=label_fraction)
    if skip_existing:
        existing = load_existing_summary_row(results_dir, tag, seed)
        if existing is not None:
            # Normalize key fields in case older rows are missing columns
            existing = dict(existing)
            existing.setdefault("label_fraction", label_fraction)
            existing.setdefault("mode", "kd" if use_kd else "hard")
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
        label_fraction=label_fraction,
    )
    append_results_row(
        results_dir=results_dir,
        filename=f"student_{tag}_metrics.csv",
        row=summary,
    )
    return summary


def build_comparison_table(all_runs: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (label_fraction, mode) with mean±std over seeds.

    Also adds KD − hard deltas at each fraction.
    """
    rows: List[Dict[str, Any]] = []
    for fraction in sorted(all_runs["label_fraction"].unique()):
        frac_df = all_runs[all_runs["label_fraction"] == fraction]
        hard = frac_df[frac_df["mode"] == "hard"]
        kd = frac_df[frac_df["mode"] == "kd"]

        def summarize(block: pd.DataFrame, mode: str) -> Dict[str, Any]:
            return {
                "label_fraction": float(fraction),
                "mode": mode,
                "n_seeds": int(len(block)),
                "n_train_used": (
                    int(block["n_train_used"].iloc[0])
                    if "n_train_used" in block.columns and len(block)
                    else ""
                ),
                "val_accuracy_mean": float(block["val_accuracy"].mean()),
                "val_accuracy_std": float(
                    block["val_accuracy"].std(ddof=1) if len(block) > 1 else 0.0
                ),
                "test_accuracy_mean": float(block["test_accuracy"].mean()),
                "test_accuracy_std": float(
                    block["test_accuracy"].std(ddof=1) if len(block) > 1 else 0.0
                ),
            }

        hard_row = summarize(hard, "hard") if len(hard) else None
        kd_row = summarize(kd, "kd") if len(kd) else None
        if hard_row:
            rows.append(hard_row)
        if kd_row:
            rows.append(kd_row)

        if hard_row and kd_row:
            rows.append(
                {
                    "label_fraction": float(fraction),
                    "mode": "kd_minus_hard",
                    "n_seeds": min(hard_row["n_seeds"], kd_row["n_seeds"]),
                    "n_train_used": hard_row["n_train_used"],
                    "val_accuracy_mean": (
                        kd_row["val_accuracy_mean"] - hard_row["val_accuracy_mean"]
                    ),
                    "val_accuracy_std": float("nan"),
                    "test_accuracy_mean": (
                        kd_row["test_accuracy_mean"] - hard_row["test_accuracy_mean"]
                    ),
                    "test_accuracy_std": float("nan"),
                }
            )
    return pd.DataFrame(rows)


def write_notes(results_dir: Path, temperature: float, alpha: float) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / "scarcity_experiment_notes.txt"
    text = (
        EXPERIMENT_NOTES
        + f"\n\nSelected KD hyperparameters for this run\n"
        + f"--------------------------------------\n"
        + f"T = {temperature}\n"
        + f"alpha = {alpha}\n"
        + f"(Chosen from M4 validation sweep / config; never from test.)\n"
    )
    path.write_text(text, encoding="utf-8")
    print(f"Saved experiment notes to {path}")
    return path


def run_scarcity(args: argparse.Namespace) -> None:
    config = load_config(Path(args.config))
    results_dir = resolve_path(config["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    fractions = [
        normalize_label_fraction(x)
        for x in (
            args.fractions.split(",")
            if args.fractions
            else [str(f) for f in ALLOWED_LABEL_FRACTIONS]
        )
    ]
    seeds = [int(x) for x in args.seeds.split(",")]
    kd_hp = load_best_kd_hyperparams(results_dir, config)
    temperature = float(args.T if args.T is not None else kd_hp["temperature"])
    alpha = float(args.alpha if args.alpha is not None else kd_hp["alpha"])

    write_notes(results_dir, temperature, alpha)

    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device_name}")
    print(f"Fractions: {fractions}")
    print(f"Seeds: {seeds}")
    print(f"KD hyperparams: T={temperature}, alpha={alpha}")
    print(
        "Teacher soft labels: FULL-data M2 logits "
        "(not a scarce-data teacher)."
    )
    n_expected = len(fractions) * 2 * len(seeds)
    print(f"Planned student runs: {n_expected}")

    print("\n=== Loading M1 data (full splits; train will be subsetted later) ===")
    _text, tokenized_splits, tokenizer, data_collator, _report = prepare_sst2_datasets(
        seed=int(config.get("data_seed", 42)),
        val_size=int(config.get("val_size", 5000)),
        max_length=int(config["max_length"]),
        tokenizer_name=str(config.get("tokenizer_name", "bert-base-uncased")),
    )

    all_summaries: List[Dict[str, Any]] = []

    # Order: for each fraction, run hard then KD so both share the same
    # newly created index file before either finishes training.
    for fraction in fractions:
        print("\n" + "#" * 72)
        print(f"# label_fraction = {fraction:.2f}")
        print("#" * 72)
        for use_kd in (False, True):
            method = "KD" if use_kd else "hard-label"
            print(f"\n--- method = {method} ---")
            for seed in seeds:
                summary = ensure_scarcity_run(
                    config=config,
                    seed=seed,
                    use_kd=use_kd,
                    temperature=temperature,
                    alpha=alpha,
                    label_fraction=fraction,
                    tokenized_splits=tokenized_splits,
                    tokenizer=tokenizer,
                    data_collator=data_collator,
                    skip_existing=bool(args.skip_existing),
                )
                all_summaries.append(summary)

    all_df = pd.DataFrame(all_summaries)
    # Keep a clean numeric fraction column
    all_df["label_fraction"] = all_df["label_fraction"].astype(float)
    all_path = results_dir / "scarcity_all_runs.csv"
    all_df.to_csv(all_path, index=False)
    print(f"\nSaved all scarcity runs to {all_path}")

    comparison = build_comparison_table(all_df)
    comparison_path = results_dir / "scarcity_comparison.csv"
    comparison.to_csv(comparison_path, index=False)
    print(f"Saved comparison table to {comparison_path}")
    print("\n=== Scarcity comparison (mean over seeds) ===")
    print(comparison.to_string(index=False))

    figures_dir = resolve_path("outputs/figures")
    plot_csv_path = results_dir / "scarcity_plot_data.csv"
    figure_path = figures_dir / "scarcity_hard_vs_kd.png"
    save_scarcity_plot_csv(comparison, plot_csv_path)
    plot_scarcity_curve(comparison, figure_path)

    master = {
        "n_runs": int(len(all_df)),
        "fractions": fractions,
        "seeds": seeds,
        "temperature": temperature,
        "alpha": alpha,
        "teacher_logits_source": "full_data_teacher_M2",
        "shared_subset_rule": (
            "one fixed index file per label_fraction for both hard and KD"
        ),
        "all_runs_csv": str(all_path),
        "comparison_csv": str(comparison_path),
        "plot_csv": str(plot_csv_path),
        "figure_png": str(figure_path),
    }
    master_path = results_dir / "scarcity_master.json"
    with open(master_path, "w", encoding="utf-8") as f:
        json.dump(master, f, indent=2)
    print(f"Saved master summary to {master_path}")
    print("\nM6 scarcity experiment finished.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M6 label scarcity: 3 fractions × hard/KD × 3 seeds = 18 runs."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "student.yaml"),
        help="Path to student.yaml",
    )
    parser.add_argument(
        "--fractions",
        type=str,
        default="0.01,0.10,1.00",
        help="Comma-separated label fractions (default: 0.01,0.10,1.00).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="0,1,2",
        help="Comma-separated training seeds (default: 0,1,2).",
    )
    parser.add_argument(
        "--T",
        type=float,
        default=None,
        help="KD temperature override (default: M4 best / config).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="KD alpha override (default: M4 best / config).",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Reuse finished runs if metrics + test preds already exist.",
    )
    return parser.parse_args()


def main() -> None:
    run_scarcity(parse_args())


if __name__ == "__main__":
    main()
