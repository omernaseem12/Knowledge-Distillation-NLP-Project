"""
M2: Fine-tune the teacher model (BERT-base) on SST-2.

What this script does:
1. Load M1 train / validation / test splits (fixed indices, seed 42).
2. Fine-tune bert-base-uncased for 3 epochs.
3. Keep the FINAL epoch weights (teacher is trained once; no test-based tuning).
4. Evaluate on validation (and also report test metrics once, for the record).
5. Save the checkpoint, run config, metrics CSV, and teacher logits + labels.

Run on Google Colab with a T4 GPU when doing the real training:

    python src/train_teacher.py --config configs/teacher.yaml

No student training and no distillation happen here.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

# Allow "from data import ..." when running: python src/train_teacher.py
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import prepare_sst2_datasets  # noqa: E402


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> Dict[str, Any]:
    """Read the teacher YAML config into a normal Python dict."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"Loaded config from {config_path}")
    return config


def resolve_path(maybe_relative: str) -> Path:
    """Turn a path from the YAML file into an absolute path under the project root."""
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def save_run_config(
    config: Dict[str, Any],
    extra: Dict[str, Any],
    output_dir: Path,
    filename: str,
) -> Path:
    """
    Save the exact settings used for this run.

    We keep both the YAML values and a few resolved runtime details
    (device, whether fp16 was actually used, warmup_steps, etc.).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": config,
        "resolved": extra,
    }
    out_path = output_dir / filename
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved run config to {out_path}")
    return out_path


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_clf_metrics(eval_pred) -> Dict[str, float]:
    """
    Metrics used during / after training.

    - accuracy: share of correct predictions
    - macro_f1: F1 averaged equally over both classes
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


def metrics_from_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """Compute accuracy and macro-F1 from saved-style numpy arrays."""
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "n_examples": int(len(labels)),
    }


# ---------------------------------------------------------------------------
# Training setup
# ---------------------------------------------------------------------------

def build_model(model_name: str, num_labels: int) -> AutoModelForSequenceClassification:
    """Load BERT with a fresh 2-class classification head for SST-2."""
    print(f"Loading teacher model: {model_name} (num_labels={num_labels})")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )
    return model


def compute_warmup_steps(
    n_train: int,
    batch_size: int,
    epochs: int,
    warmup_ratio: float,
) -> int:
    """
    Hugging Face TrainingArguments (current version) wants warmup_steps,
    not warmup_ratio. So we convert 6% of total steps into an integer step count.
    """
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    print(
        f"Warmup: ratio={warmup_ratio} → {warmup_steps} steps "
        f"(total_steps≈{total_steps})"
    )
    return warmup_steps


def use_fp16(config_fp16: bool) -> bool:
    """
    Only turn on FP16 when the config asks for it AND a CUDA GPU is available.

    On a Mac CPU this returns False even if the YAML says fp16: true.
    """
    enabled = bool(config_fp16) and torch.cuda.is_available()
    print(f"FP16 requested={config_fp16}, CUDA available={torch.cuda.is_available()} → using_fp16={enabled}")
    return enabled


def build_training_arguments(
    config: Dict[str, Any],
    output_dir: Path,
    warmup_steps: int,
    fp16: bool,
) -> TrainingArguments:
    """Create Hugging Face TrainingArguments from our YAML settings."""
    return TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=int(config["epochs"]),
        learning_rate=float(config["learning_rate"]),
        per_device_train_batch_size=int(config["batch_size"]),
        per_device_eval_batch_size=int(config["batch_size"]),
        weight_decay=float(config["weight_decay"]),
        warmup_steps=warmup_steps,
        lr_scheduler_type=str(config.get("lr_scheduler_type", "linear")),
        eval_strategy="epoch",
        save_strategy="epoch",
        # Teacher: keep the FINAL epoch, not the best validation checkpoint.
        load_best_model_at_end=bool(config.get("load_best_model_at_end", False)),
        fp16=fp16,
        logging_strategy="epoch",
        report_to=[],  # no wandb / tensorboard unless we add it later
        seed=int(config["seed"]),
        remove_unused_columns=True,
    )


# ---------------------------------------------------------------------------
# Logits export
# ---------------------------------------------------------------------------

def save_logits_and_labels(
    split_name: str,
    logits: np.ndarray,
    labels: np.ndarray,
    logits_dir: Path,
) -> Tuple[Path, Path]:
    """
    Save raw teacher logits and gold labels for one split.

    File names follow the blueprint style:
      teacher_train.npy / teacher_train_labels.npy
      teacher_val.npy   / teacher_val_labels.npy
      teacher_test.npy  / teacher_test_labels.npy
    """
    logits_dir.mkdir(parents=True, exist_ok=True)

    # Map DatasetDict key "validation" → short name "val" for file names
    short = {"train": "train", "validation": "val", "test": "test"}[split_name]

    logits_path = logits_dir / f"teacher_{short}.npy"
    labels_path = logits_dir / f"teacher_{short}_labels.npy"

    np.save(logits_path, logits.astype(np.float32))
    np.save(labels_path, labels.astype(np.int64))

    print(
        f"Saved {split_name}: logits {tuple(logits.shape)} → {logits_path.name}, "
        f"labels {tuple(labels.shape)} → {labels_path.name}"
    )
    return logits_path, labels_path


def export_all_logits(
    trainer: Trainer,
    tokenized_splits,
    logits_dir: Path,
) -> Dict[str, Dict[str, float]]:
    """
    Run the trained teacher on train / validation / test.

    Saves .npy files immediately per split, then returns metric rows.
    """
    metrics_rows: Dict[str, Dict[str, float]] = {}

    for split_name in ("train", "validation", "test"):
        print(f"\nGenerating teacher logits for split: {split_name}")
        prediction_output = trainer.predict(tokenized_splits[split_name])
        logits = np.asarray(prediction_output.predictions)
        labels = np.asarray(prediction_output.label_ids)

        # Save right away so a crash later does not lose this split
        save_logits_and_labels(split_name, logits, labels, logits_dir)

        split_metrics = metrics_from_predictions(logits, labels)
        metrics_rows[split_name] = split_metrics
        print(
            f"  {split_name} accuracy={split_metrics['accuracy']:.4f}, "
            f"macro_f1={split_metrics['macro_f1']:.4f}"
        )

    return metrics_rows


def save_metrics_csv(
    metrics_rows: Dict[str, Dict[str, float]],
    results_dir: Path,
    filename: str,
) -> Path:
    """Write accuracy / macro-F1 for each split into a CSV file."""
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split_name, values in metrics_rows.items():
        rows.append(
            {
                "split": split_name,
                "accuracy": values["accuracy"],
                "macro_f1": values["macro_f1"],
                "n_examples": values["n_examples"],
            }
        )
    df = pd.DataFrame(rows)
    out_path = results_dir / filename
    df.to_csv(out_path, index=False)
    print(f"\nSaved metrics CSV to {out_path}")
    print(df.to_string(index=False))
    return out_path


# ---------------------------------------------------------------------------
# Main training flow
# ---------------------------------------------------------------------------

def train_teacher(config_path: Path) -> None:
    """Full M2 pipeline: data → train once → eval → save checkpoint + logits."""
    config = load_config(config_path)

    output_dir = resolve_path(config["output_dir"])
    logits_dir = resolve_path(config["logits_dir"])
    results_dir = resolve_path(config["results_dir"])

    seed = int(config["seed"])
    set_seed(seed)

    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device_name}")

    # ------------------------------------------------------------------
    # 1) Load processed SST-2 splits from M1
    # ------------------------------------------------------------------
    print("\n=== Loading M1 SST-2 splits ===")
    _text_splits, tokenized_splits, tokenizer, data_collator, _report = prepare_sst2_datasets(
        seed=seed,
        val_size=int(config.get("val_size", 5000)),
        max_length=int(config["max_length"]),
        tokenizer_name=str(config["model_name"]),  # same vocab as bert-base-uncased
    )

    n_train = len(tokenized_splits["train"])
    print(f"Train size for teacher: {n_train}")

    # ------------------------------------------------------------------
    # 2) Build model + Trainer
    # ------------------------------------------------------------------
    model = build_model(config["model_name"], int(config["num_labels"]))

    warmup_steps = compute_warmup_steps(
        n_train=n_train,
        batch_size=int(config["batch_size"]),
        epochs=int(config["epochs"]),
        warmup_ratio=float(config["warmup_ratio"]),
    )
    fp16 = use_fp16(bool(config.get("fp16", True)))

    training_args = build_training_arguments(
        config=config,
        output_dir=output_dir,
        warmup_steps=warmup_steps,
        fp16=fp16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_splits["train"],
        # Validation is for monitoring only. We do NOT pick hyperparameters from test.
        eval_dataset=tokenized_splits["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_clf_metrics,
    )

    # Save config before training so we still have a record if training crashes
    save_run_config(
        config=config,
        extra={
            "config_path": str(config_path),
            "device": device_name,
            "fp16_used": fp16,
            "warmup_steps": warmup_steps,
            "n_train": n_train,
            "n_validation": len(tokenized_splits["validation"]),
            "n_test": len(tokenized_splits["test"]),
            "model_selection": "final_epoch",
        },
        output_dir=output_dir,
        filename=str(config.get("config_save_name", "teacher_run_config.json")),
    )

    # ------------------------------------------------------------------
    # 3) Fine-tune once
    # ------------------------------------------------------------------
    print("\n=== Fine-tuning teacher (one run) ===")
    train_result = trainer.train()
    print(f"Training finished. Runtime metrics: {train_result.metrics}")

    # Save the final teacher checkpoint immediately
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved teacher checkpoint to {output_dir}")

    # ------------------------------------------------------------------
    # 4) Evaluate on validation (selection / sanity), then report test once
    # ------------------------------------------------------------------
    print("\n=== Validation evaluation (not used for hyperparameter search here) ===")
    val_metrics = trainer.evaluate(tokenized_splits["validation"])
    print(val_metrics)

    # Test metrics are for the final report only — do not tune on them.
    print("\n=== Test evaluation (report only; do not tune on this) ===")
    test_metrics = trainer.evaluate(tokenized_splits["test"])
    print(test_metrics)

    # ------------------------------------------------------------------
    # 5) Generate and save logits + labels for all splits
    # ------------------------------------------------------------------
    print("\n=== Exporting teacher logits ===")
    metrics_rows = export_all_logits(trainer, tokenized_splits, logits_dir)

    save_metrics_csv(
        metrics_rows=metrics_rows,
        results_dir=results_dir,
        filename=str(config.get("metrics_csv", "teacher_metrics.csv")),
    )

    print("\nM2 teacher training finished.")
    print("Next: use the saved logits in student / distillation training (M3+).")


def parse_args() -> argparse.Namespace:
    """CLI: path to the teacher YAML config."""
    parser = argparse.ArgumentParser(description="Fine-tune the SST-2 teacher (M2).")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "teacher.yaml"),
        help="Path to teacher.yaml",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_teacher(Path(args.config))


if __name__ == "__main__":
    main()
