"""
M7: Build the master results table from saved M2–M6 outputs.

Combines ONLY real saved experiment files. Missing values stay blank.
Optional experiments that were never run are marked as skipped.

Models included:
1. Teacher BERT-base                          (M2 + M5)
2. DistilBERT reference                       (M5 size/speed; no SST-2 fine-tune)
3. Hard-label small BERT student              (M3/M4 + M5)
4. Logit KD small BERT student (best T/α)     (M4 + M5)
5. Hidden-state KD student                    (optional — skipped if absent)
6. BiLSTM student                             (optional — skipped if absent)

Run:

    python src/build_master_table.py

Writes:
    outputs/results/master_table.csv
    outputs/results/master_table_notes.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import yaml

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from train_student import run_tag  # noqa: E402


def resolve_path(maybe_relative: str) -> Path:
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def nan() -> float:
    return float("nan")


def mean_std(values: List[float]) -> Dict[str, float]:
    """Mean and sample std; single value → std = 0."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return {"mean": nan(), "std": nan(), "n": 0}
    if len(arr) == 1:
        return {"mean": float(arr[0]), "std": 0.0, "n": 1}
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)),
        "n": int(len(arr)),
    }


def dedupe_seed_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep one row per seed (last wins).

    Some Colab resumes appended duplicate seed rows to metrics CSVs.
    """
    if "seed" not in df.columns:
        return df.copy()
    return df.drop_duplicates(subset=["seed"], keep="last").sort_values("seed")


def load_teacher_quality(results_dir: Path) -> Dict[str, Any]:
    path = results_dir / "teacher_metrics.csv"
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    df = pd.read_csv(path)
    test = df[df["split"].astype(str).str.lower() == "test"]
    if test.empty:
        return {"status": "missing_test_row", "path": str(path)}
    row = test.iloc[0]
    return {
        "status": "ok",
        "path": str(path),
        "test_accuracy": float(row["accuracy"]),
        "test_macro_f1": float(row["macro_f1"]),
        "n_examples": int(row.get("n_examples", 0)),
    }


def load_student_quality(results_dir: Path, metrics_name: str) -> Dict[str, Any]:
    path = results_dir / metrics_name
    if not path.is_file():
        return {"status": "missing", "path": str(path)}
    df = dedupe_seed_rows(pd.read_csv(path))
    if df.empty or "test_accuracy" not in df.columns:
        return {"status": "empty", "path": str(path)}

    acc = mean_std([float(x) for x in df["test_accuracy"].tolist()])
    if "test_macro_f1" in df.columns:
        f1 = mean_std([float(x) for x in df["test_macro_f1"].tolist()])
    else:
        f1 = {"mean": nan(), "std": nan(), "n": 0}

    val_acc = (
        mean_std([float(x) for x in df["val_accuracy"].tolist()])
        if "val_accuracy" in df.columns
        else {"mean": nan(), "std": nan(), "n": 0}
    )

    params = None
    if "total_params" in df.columns and not df["total_params"].isna().all():
        params = int(df["total_params"].dropna().iloc[0])

    temperature = None
    alpha = None
    if "temperature" in df.columns:
        tvals = df["temperature"].dropna()
        if len(tvals):
            temperature = float(tvals.iloc[0])
    if "alpha" in df.columns:
        avals = df["alpha"].dropna()
        if len(avals):
            alpha = float(avals.iloc[0])

    return {
        "status": "ok",
        "path": str(path),
        "n_seeds": int(acc["n"]),
        "test_accuracy_mean": acc["mean"],
        "test_accuracy_std": acc["std"],
        "test_macro_f1_mean": f1["mean"],
        "test_macro_f1_std": f1["std"],
        "val_accuracy_mean": val_acc["mean"],
        "val_accuracy_std": val_acc["std"],
        "total_params": params,
        "temperature": temperature,
        "alpha": alpha,
        "seeds": [int(s) for s in df["seed"].tolist()] if "seed" in df.columns else [],
    }


def load_efficiency(results_dir: Path) -> pd.DataFrame:
    path = results_dir / "efficiency.csv"
    if not path.is_file():
        return pd.DataFrame()
    return pd.read_csv(path)


def efficiency_row(eff_df: pd.DataFrame, role: str) -> Optional[pd.Series]:
    if eff_df.empty or "role" not in eff_df.columns:
        return None
    rows = eff_df[eff_df["role"] == role]
    if rows.empty:
        return None
    return rows.iloc[0]


def get_best_kd_tag(results_dir: Path, student_cfg: Dict[str, Any]) -> str:
    """Prefer M4 best config; fall back to student.yaml defaults.

    Tag format matches train_student.run_tag, e.g. kd_T2p0_a0p5.
    """
    best_path = results_dir / "kd_best_config.json"
    if best_path.is_file():
        with open(best_path, "r", encoding="utf-8") as f:
            best = json.load(f)
        t = float(best["temperature"])
        a = float(best["alpha"])
    else:
        t = float(student_cfg.get("temperature", 2.0))
        a = float(student_cfg.get("alpha", 0.5))
    return run_tag(True, t, a)


def find_optional_metrics(results_dir: Path, patterns: List[str]) -> Optional[Path]:
    """Return first matching metrics CSV for optional experiments, else None."""
    for pattern in patterns:
        matches = sorted(results_dir.glob(pattern))
        if matches:
            return matches[0]
    return None


def blank_row(base: Dict[str, Any]) -> Dict[str, Any]:
    """Start a master-table row with NaNs for numeric metrics."""
    row = dict(base)
    numeric_keys = [
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "val_accuracy_mean",
        "val_accuracy_std",
        "total_params",
        "disk_size_mb",
        "latency_bs1_median_ms",
        "latency_bs1_p95_ms",
        "latency_bs32_median_ms",
        "latency_bs32_p95_ms",
        "throughput_bs32_examples_per_sec",
        "accuracy_retention",
        "compression_ratio_vs_teacher",
        "speedup_bs1_vs_teacher",
        "speedup_bs32_vs_teacher",
        "n_seeds",
    ]
    for key in numeric_keys:
        row.setdefault(key, nan())
    return row


def attach_efficiency(row: Dict[str, Any], eff: Optional[pd.Series]) -> None:
    """Copy efficiency fields when present; leave blank otherwise."""
    if eff is None:
        row["efficiency_source"] = ""
        return

    mapping = {
        "total_params": "total_params",
        "disk_size_mb": "disk_size_mb",
        "latency_bs1_median_ms": "latency_bs1_median_ms",
        "latency_bs1_p95_ms": "latency_bs1_p95_ms",
        "latency_bs32_median_ms": "latency_bs32_median_ms",
        "latency_bs32_p95_ms": "latency_bs32_p95_ms",
        "throughput_bs32_examples_per_sec": "throughput_bs32_examples_per_sec",
        "compression_ratio_vs_teacher": "compression_ratio_vs_teacher",
        "speedup_bs1_vs_teacher": "speedup_bs1_vs_teacher",
        "speedup_bs32_vs_teacher": "speedup_bs32_vs_teacher",
    }
    for out_key, in_key in mapping.items():
        if in_key in eff and pd.notna(eff[in_key]):
            row[out_key] = float(eff[in_key]) if out_key != "total_params" else int(eff[in_key])
    row["efficiency_source"] = "outputs/results/efficiency.csv"


def retention(student_acc: float, teacher_acc: float) -> float:
    if np.isnan(student_acc) or np.isnan(teacher_acc) or teacher_acc <= 0:
        return nan()
    return float(student_acc / teacher_acc)


def build_master_table(
    results_dir: Path,
    student_cfg: Dict[str, Any],
) -> tuple[pd.DataFrame, str]:
    """
    Assemble the master table and a plain-language notes string.
    """
    results_dir = Path(results_dir)
    notes: List[str] = [
        "M7 master table notes",
        "=====================",
        "",
        "This table uses ONLY saved experiment outputs.",
        "Blank / NaN means the value was not available — it was not invented.",
        "Accuracy/F1 means are over seeds when multiple seeds exist.",
        "Efficiency (size/latency/throughput) comes from M5 (one CPU run).",
        "",
    ]

    teacher_q = load_teacher_quality(results_dir)
    kd_tag = get_best_kd_tag(results_dir, student_cfg)
    hard_q = load_student_quality(results_dir, "student_hard_metrics.csv")
    kd_q = load_student_quality(results_dir, f"student_{kd_tag}_metrics.csv")
    eff_df = load_efficiency(results_dir)

    teacher_acc = (
        float(teacher_q["test_accuracy"]) if teacher_q.get("status") == "ok" else nan()
    )

    rows: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1) Teacher
    # ------------------------------------------------------------------
    teacher_row = blank_row(
        {
            "model_name": "bert-base-uncased",
            "role": "teacher",
            "training_method": "full_finetune",
            "status": "completed" if teacher_q.get("status") == "ok" else "missing_metrics",
            "milestone_sources": "M2,M5",
            "optional": False,
        }
    )
    if teacher_q.get("status") == "ok":
        teacher_row["test_accuracy_mean"] = float(teacher_q["test_accuracy"])
        teacher_row["test_accuracy_std"] = 0.0
        teacher_row["test_macro_f1_mean"] = float(teacher_q["test_macro_f1"])
        teacher_row["test_macro_f1_std"] = 0.0
        teacher_row["n_seeds"] = 1
        teacher_row["accuracy_retention"] = 1.0
        teacher_row["quality_source"] = teacher_q["path"]
        notes.append(f"Teacher test accuracy from {teacher_q['path']}")
    else:
        notes.append(f"Teacher quality MISSING: {teacher_q}")
    attach_efficiency(teacher_row, efficiency_row(eff_df, "teacher"))
    if teacher_row.get("total_params") and not np.isnan(teacher_row["total_params"]):
        teacher_row["compression_ratio_vs_teacher"] = 1.0
        teacher_row["speedup_bs1_vs_teacher"] = 1.0
        teacher_row["speedup_bs32_vs_teacher"] = 1.0
    rows.append(teacher_row)

    # ------------------------------------------------------------------
    # 2) DistilBERT reference
    # ------------------------------------------------------------------
    distil_row = blank_row(
        {
            "model_name": "distilbert-base-uncased",
            "role": "distilbert_ref",
            "training_method": "reference_architecture_only",
            "status": "efficiency_only",
            "milestone_sources": "M5",
            "optional": True,
            "notes": (
                "DistilBERT used as a public size/speed reference. "
                "No SST-2 fine-tuned accuracy/F1 was saved for this project."
            ),
        }
    )
    distil_eff = efficiency_row(eff_df, "distilbert_ref")
    if distil_eff is not None:
        attach_efficiency(distil_row, distil_eff)
        distil_row["status"] = "efficiency_only"
        notes.append(
            "DistilBERT: efficiency from M5 only; accuracy/F1 left blank "
            "(not fine-tuned / no metrics CSV)."
        )
    else:
        distil_row["status"] = "skipped"
        distil_row["notes"] = "DistilBERT efficiency row not found in efficiency.csv"
        notes.append("DistilBERT: SKIPPED (no efficiency row).")
    # Do NOT invent accuracy/retention for DistilBERT
    rows.append(distil_row)

    # ------------------------------------------------------------------
    # 3) Hard-label student
    # ------------------------------------------------------------------
    hard_row = blank_row(
        {
            "model_name": str(student_cfg.get("model_name", "google/bert_uncased_L-4_H-256_A-4")),
            "role": "hard_student",
            "training_method": "hard_label",
            "status": "completed" if hard_q.get("status") == "ok" else "missing_metrics",
            "milestone_sources": "M3,M4,M5",
            "optional": False,
            "label_fraction": 1.0,
        }
    )
    if hard_q.get("status") == "ok":
        hard_row["test_accuracy_mean"] = hard_q["test_accuracy_mean"]
        hard_row["test_accuracy_std"] = hard_q["test_accuracy_std"]
        hard_row["test_macro_f1_mean"] = hard_q["test_macro_f1_mean"]
        hard_row["test_macro_f1_std"] = hard_q["test_macro_f1_std"]
        hard_row["val_accuracy_mean"] = hard_q["val_accuracy_mean"]
        hard_row["val_accuracy_std"] = hard_q["val_accuracy_std"]
        hard_row["n_seeds"] = hard_q["n_seeds"]
        hard_row["accuracy_retention"] = retention(
            hard_q["test_accuracy_mean"], teacher_acc
        )
        hard_row["quality_source"] = hard_q["path"]
        if hard_q.get("total_params") is not None:
            hard_row["total_params"] = hard_q["total_params"]
        notes.append(
            f"Hard-label: {hard_q['n_seeds']} seeds from {hard_q['path']} "
            f"(duplicates by seed removed)."
        )
    else:
        notes.append(f"Hard-label quality MISSING: {hard_q}")
    attach_efficiency(hard_row, efficiency_row(eff_df, "hard_student"))
    rows.append(hard_row)

    # ------------------------------------------------------------------
    # 4) Logit KD student (best T/alpha)
    # ------------------------------------------------------------------
    kd_row = blank_row(
        {
            "model_name": str(student_cfg.get("model_name", "google/bert_uncased_L-4_H-256_A-4")),
            "role": "kd_student_logit",
            "training_method": "logit_kd",
            "status": "completed" if kd_q.get("status") == "ok" else "missing_metrics",
            "milestone_sources": "M4,M5",
            "optional": False,
            "label_fraction": 1.0,
            "kd_tag": kd_tag,
            "temperature": kd_q.get("temperature"),
            "alpha": kd_q.get("alpha"),
        }
    )
    if kd_q.get("status") == "ok":
        kd_row["test_accuracy_mean"] = kd_q["test_accuracy_mean"]
        kd_row["test_accuracy_std"] = kd_q["test_accuracy_std"]
        kd_row["test_macro_f1_mean"] = kd_q["test_macro_f1_mean"]
        kd_row["test_macro_f1_std"] = kd_q["test_macro_f1_std"]
        kd_row["val_accuracy_mean"] = kd_q["val_accuracy_mean"]
        kd_row["val_accuracy_std"] = kd_q["val_accuracy_std"]
        kd_row["n_seeds"] = kd_q["n_seeds"]
        kd_row["accuracy_retention"] = retention(kd_q["test_accuracy_mean"], teacher_acc)
        kd_row["quality_source"] = kd_q["path"]
        if kd_q.get("total_params") is not None:
            kd_row["total_params"] = kd_q["total_params"]
        notes.append(
            f"Logit KD ({kd_tag}): {kd_q['n_seeds']} seeds from {kd_q['path']}. "
            "T/alpha chosen by validation in M4."
        )
    else:
        notes.append(f"Logit KD quality MISSING for tag {kd_tag}: {kd_q}")
    attach_efficiency(kd_row, efficiency_row(eff_df, "kd_student"))
    rows.append(kd_row)

    # ------------------------------------------------------------------
    # 5) Hidden-state KD (optional)
    # ------------------------------------------------------------------
    hidden_metrics = find_optional_metrics(
        results_dir,
        [
            "student_kd_hidden*_metrics.csv",
            "student_hidden*_metrics.csv",
            "student_pkd*_metrics.csv",
        ],
    )
    hidden_row = blank_row(
        {
            "model_name": str(student_cfg.get("model_name", "google/bert_uncased_L-4_H-256_A-4")),
            "role": "kd_student_hidden",
            "training_method": "hidden_state_kd",
            "status": "skipped",
            "milestone_sources": "",
            "optional": True,
            "notes": "Optional RQ4 experiment was not run in this project.",
        }
    )
    if hidden_metrics is not None:
        hq = load_student_quality(results_dir, hidden_metrics.name)
        if hq.get("status") == "ok":
            hidden_row["status"] = "completed"
            hidden_row["milestone_sources"] = "optional"
            hidden_row["test_accuracy_mean"] = hq["test_accuracy_mean"]
            hidden_row["test_accuracy_std"] = hq["test_accuracy_std"]
            hidden_row["test_macro_f1_mean"] = hq["test_macro_f1_mean"]
            hidden_row["test_macro_f1_std"] = hq["test_macro_f1_std"]
            hidden_row["n_seeds"] = hq["n_seeds"]
            hidden_row["accuracy_retention"] = retention(
                hq["test_accuracy_mean"], teacher_acc
            )
            hidden_row["quality_source"] = hq["path"]
            hidden_row["notes"] = f"Loaded from {hidden_metrics.name}"
            notes.append(f"Hidden-state KD: FOUND {hidden_metrics.name}")
        else:
            notes.append(f"Hidden-state KD file found but unusable: {hq}")
    else:
        notes.append("Hidden-state KD: SKIPPED (no metrics CSV found).")
    rows.append(hidden_row)

    # ------------------------------------------------------------------
    # 6) BiLSTM student (optional)
    # ------------------------------------------------------------------
    bilstm_metrics = find_optional_metrics(
        results_dir,
        [
            "student_bilstm*_metrics.csv",
            "student_lstm*_metrics.csv",
        ],
    )
    bilstm_row = blank_row(
        {
            "model_name": "BiLSTM",
            "role": "bilstm_student",
            "training_method": "hard_or_kd",
            "status": "skipped",
            "milestone_sources": "",
            "optional": True,
            "notes": "Optional BiLSTM student was not run in this project.",
        }
    )
    if bilstm_metrics is not None:
        bq = load_student_quality(results_dir, bilstm_metrics.name)
        if bq.get("status") == "ok":
            bilstm_row["status"] = "completed"
            bilstm_row["milestone_sources"] = "optional"
            bilstm_row["test_accuracy_mean"] = bq["test_accuracy_mean"]
            bilstm_row["test_accuracy_std"] = bq["test_accuracy_std"]
            bilstm_row["test_macro_f1_mean"] = bq["test_macro_f1_mean"]
            bilstm_row["test_macro_f1_std"] = bq["test_macro_f1_std"]
            bilstm_row["n_seeds"] = bq["n_seeds"]
            bilstm_row["accuracy_retention"] = retention(
                bq["test_accuracy_mean"], teacher_acc
            )
            bilstm_row["quality_source"] = bq["path"]
            bilstm_row["notes"] = f"Loaded from {bilstm_metrics.name}"
            notes.append(f"BiLSTM: FOUND {bilstm_metrics.name}")
        else:
            notes.append(f"BiLSTM file found but unusable: {bq}")
    else:
        notes.append("BiLSTM student: SKIPPED (no metrics CSV found).")
    rows.append(bilstm_row)

    # Consistency checks (same metric definitions)
    notes.extend(
        [
            "",
            "Consistency checks",
            "------------------",
            "- Quality metric: test-set accuracy / macro-F1 on the fixed M1 test split.",
            "- Retention: model_test_accuracy / teacher_test_accuracy.",
            "- Compression: teacher_params / model_params (from M5).",
            "- Speed-up: teacher_median_latency / model_median_latency (M5, same CPU settings).",
            "- Hard and KD students share architecture; efficiency differences are noise only.",
            "",
            "Related files (not duplicated here)",
            "-----------------------------------",
            "- M4 sweep: outputs/results/kd_sweep_seed0.csv",
            "- M4 McNemar: outputs/results/kd_vs_hard_mcnemar.csv",
            "- M6 scarcity: outputs/results/scarcity_comparison.csv",
            "- M5 efficiency: outputs/results/efficiency.csv",
        ]
    )

    # Column order for the report
    preferred = [
        "model_name",
        "role",
        "training_method",
        "status",
        "optional",
        "n_seeds",
        "test_accuracy_mean",
        "test_accuracy_std",
        "test_macro_f1_mean",
        "test_macro_f1_std",
        "val_accuracy_mean",
        "val_accuracy_std",
        "total_params",
        "disk_size_mb",
        "latency_bs1_median_ms",
        "latency_bs1_p95_ms",
        "latency_bs32_median_ms",
        "latency_bs32_p95_ms",
        "throughput_bs32_examples_per_sec",
        "accuracy_retention",
        "compression_ratio_vs_teacher",
        "speedup_bs1_vs_teacher",
        "speedup_bs32_vs_teacher",
        "temperature",
        "alpha",
        "kd_tag",
        "label_fraction",
        "milestone_sources",
        "quality_source",
        "efficiency_source",
        "notes",
    ]
    df = pd.DataFrame(rows)
    ordered = [c for c in preferred if c in df.columns] + [
        c for c in df.columns if c not in preferred
    ]
    df = df[ordered]
    return df, "\n".join(notes)


def run_build(args: argparse.Namespace) -> Path:
    student_cfg = load_yaml(resolve_path(args.student_config))
    results_dir = resolve_path(
        args.results_dir
        if args.results_dir
        else student_cfg.get("results_dir", "outputs/results")
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    master_df, notes = build_master_table(results_dir, student_cfg)
    out_csv = results_dir / "master_table.csv"
    master_df.to_csv(out_csv, index=False)

    notes_path = results_dir / "master_table_notes.txt"
    notes_path.write_text(notes + "\n", encoding="utf-8")

    print(f"Saved master table to {out_csv}")
    print(f"Saved notes to {notes_path}")
    # Readable console view
    show_cols = [
        c
        for c in [
            "model_name",
            "role",
            "status",
            "n_seeds",
            "test_accuracy_mean",
            "test_accuracy_std",
            "test_macro_f1_mean",
            "total_params",
            "disk_size_mb",
            "latency_bs1_median_ms",
            "throughput_bs32_examples_per_sec",
            "accuracy_retention",
            "compression_ratio_vs_teacher",
            "speedup_bs1_vs_teacher",
        ]
        if c in master_df.columns
    ]
    print("\n=== Master table (key columns) ===")
    print(master_df[show_cols].to_string(index=False))
    print("\n" + notes)
    return out_csv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M7: build master_table.csv from saved experiment results."
    )
    parser.add_argument(
        "--student_config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "student.yaml"),
        help="Student YAML (for model name / default KD hyperparams).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="",
        help="Folder with metrics CSVs (default: outputs/results).",
    )
    return parser.parse_args()


def main() -> None:
    run_build(parse_args())


if __name__ == "__main__":
    main()
