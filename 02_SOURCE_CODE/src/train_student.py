"""
Train the student model: hard-label baseline (M3), logit KD (M4), or scarcity (M6).

Default student (same architecture for both modes):
    google/bert_uncased_L-4_H-256_A-4

Hard-label run:

    python src/train_student.py --config configs/student.yaml --seeds 0,1,2

Logit knowledge-distillation run (needs M2 teacher logits + labels):

    python src/train_student.py --config configs/student.yaml --kd --T 2 --alpha 0.5 --seed 0

Label scarcity (M6) — same subset for hard and KD:

    python src/train_student.py --config configs/student.yaml --label_fraction 0.01 --seeds 0,1,2
    python src/train_student.py --config configs/student.yaml --kd --T 2 --alpha 0.5 --label_fraction 0.01 --seeds 0,1,2

Or run all 18 experiments with:

    python src/run_scarcity.py --config configs/student.yaml

KD loss:
    alpha * CrossEntropy(student, hard labels)
  + (1 - alpha) * (T ** 2) * KL(softmax(teacher / T) || softmax(student / T))

Important rules:
- Same data + bert-base-uncased tokenizer as the teacher (M1 splits — never change them).
- Same training settings for hard-label and KD; only the loss / teacher signal differs.
- Pick the best checkpoint by validation accuracy (not test).
- Never tune T / alpha on the test set.
- M6: hard and KD must share the SAME fixed train subset for a given fraction.
- M6: teacher soft labels always come from the teacher trained on the FULL train set.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score
from transformers import (
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import prepare_sst2_datasets  # noqa: E402
from losses import kd_loss  # noqa: E402
from models import count_parameters, load_student_model  # noqa: E402


# ---------------------------------------------------------------------------
# Config / path helpers
# ---------------------------------------------------------------------------

def load_config(config_path: Path) -> Dict[str, Any]:
    """Load student YAML into a dict."""
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    print(f"Loaded config from {config_path}")
    return config


def resolve_path(maybe_relative: str) -> Path:
    """Resolve a YAML path against the project root."""
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def use_fp16(config_fp16: bool) -> bool:
    """FP16 only when requested and CUDA is available (Colab T4)."""
    enabled = bool(config_fp16) and torch.cuda.is_available()
    print(
        f"FP16 requested={config_fp16}, "
        f"CUDA={torch.cuda.is_available()} → using_fp16={enabled}"
    )
    return enabled


def compute_warmup_steps(
    n_train: int,
    batch_size: int,
    epochs: int,
    warmup_ratio: float,
) -> int:
    """Convert warmup_ratio (e.g. 0.06) into an integer warmup_steps."""
    steps_per_epoch = math.ceil(n_train / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)
    print(
        f"Warmup: ratio={warmup_ratio} → {warmup_steps} steps "
        f"(total_steps≈{total_steps})"
    )
    return warmup_steps


ALLOWED_LABEL_FRACTIONS = (0.01, 0.10, 1.00)


def normalize_label_fraction(value: float) -> float:
    """
    Accept only the M6 fractions: 0.01, 0.10, 1.00.

    0.1 is treated as 0.10.
    """
    value = float(value)
    for allowed in ALLOWED_LABEL_FRACTIONS:
        if abs(value - allowed) < 1e-9:
            return float(allowed)
    raise ValueError(
        f"Unsupported --label_fraction={value}. "
        f"Allowed values: {list(ALLOWED_LABEL_FRACTIONS)}"
    )


def format_fraction_tag(label_fraction: float) -> str:
    """0.01 → 0p01, 0.10 → 0p10, 1.00 → 1p00 (filesystem-safe)."""
    return f"{normalize_label_fraction(label_fraction):.2f}".replace(".", "p")


def run_tag(
    use_kd: bool,
    temperature: float,
    alpha: float,
    label_fraction: Optional[float] = None,
) -> str:
    """
    Short folder/file tag for hard vs KD runs.

    When label_fraction is None (normal M3/M4), keep the old names:
        hard
        kd_T2p0_a0p5

    When label_fraction is set (M6 scarcity), always append the fraction so
    scarce runs never overwrite full-data checkpoints:
        hard_f0p01
        kd_T2p0_a0p5_f0p10
    """
    if use_kd:
        t_str = str(temperature).replace(".", "p")
        a_str = str(alpha).replace(".", "p")
        base = f"kd_T{t_str}_a{a_str}"
    else:
        base = "hard"

    if label_fraction is None:
        return base
    return f"{base}_f{format_fraction_tag(label_fraction)}"


def scarcity_indices_path(
    label_fraction: float,
    indices_dir: Optional[Path] = None,
) -> Path:
    """Where we save the fixed train-subset indices for one fraction."""
    folder = indices_dir or (PROJECT_ROOT / "outputs" / "data" / "scarcity")
    return folder / f"train_indices_frac{format_fraction_tag(label_fraction)}.npy"


def get_or_create_train_subset_indices(
    n_train: int,
    label_fraction: float,
    subset_seed: int = 42,
    indices_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, Path]:
    """
    Build (or reload) a fixed random subset of training row indices.

    Critical M6 rule:
        The same indices are reused for hard-label AND KD at this fraction.
        Training seeds (0/1/2) change model init only — not which examples.

    Indices are sorted for stable Dataset.select order and saved to disk so
    later runs cannot accidentally draw a different subset.
    """
    label_fraction = normalize_label_fraction(label_fraction)
    out_path = scarcity_indices_path(label_fraction, indices_dir=indices_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_keep = int(round(n_train * label_fraction))
    n_keep = max(1, min(n_train, n_keep))

    if out_path.is_file():
        indices = np.load(out_path).astype(np.int64)
        if indices.ndim != 1:
            raise ValueError(f"Expected 1-D indices in {out_path}, got {indices.shape}")
        if len(indices) != n_keep:
            raise ValueError(
                f"Saved scarcity indices in {out_path} have length {len(indices)}, "
                f"but fraction={label_fraction} of n_train={n_train} expects {n_keep}. "
                "Delete the file only if you intentionally want a new subset."
            )
        if indices.min() < 0 or indices.max() >= n_train:
            raise ValueError(
                f"Scarcity indices in {out_path} are out of range for n_train={n_train}."
            )
        print(
            f"Loaded fixed train subset: fraction={label_fraction:.2f}, "
            f"n={len(indices)} / {n_train} from {out_path}"
        )
        return indices, out_path

    # First time for this fraction: draw once, save forever
    rng = np.random.default_rng(int(subset_seed))
    indices = np.sort(rng.choice(n_train, size=n_keep, replace=False).astype(np.int64))
    np.save(out_path, indices)
    print(
        f"Created fixed train subset: fraction={label_fraction:.2f}, "
        f"n={len(indices)} / {n_train}, subset_seed={subset_seed} → {out_path}"
    )
    return indices, out_path


def apply_train_label_fraction(
    splits: Dict[str, Any],
    label_fraction: float,
    subset_seed: int = 42,
    indices_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], np.ndarray, Path]:
    """
    Keep validation/test unchanged; subset ONLY the training split.

    Call this AFTER attaching full-data teacher logits (KD), so soft labels
    stay aligned with the selected rows. Soft labels still come from the
    teacher trained on the FULL training set (M2) — we only use fewer rows.
    """
    label_fraction = normalize_label_fraction(label_fraction)
    n_train = len(splits["train"])
    indices, path = get_or_create_train_subset_indices(
        n_train=n_train,
        label_fraction=label_fraction,
        subset_seed=subset_seed,
        indices_dir=indices_dir,
    )

    new_splits = dict(splits)
    if abs(label_fraction - 1.0) < 1e-9 and len(indices) == n_train:
        # Full data: still use the saved index file for bookkeeping, but the
        # selected set is the entire train split.
        print("label_fraction=1.00 → using the full training split.")
    new_splits["train"] = splits["train"].select(indices.tolist())
    print(
        f"Train size after scarcity subset: {len(new_splits['train'])} "
        f"(val={len(new_splits['validation'])}, test={len(new_splits['test'])} unchanged)"
    )
    return new_splits, indices, path


# ---------------------------------------------------------------------------
# Metrics + epoch logging
# ---------------------------------------------------------------------------

def compute_clf_metrics(eval_pred) -> Dict[str, float]:
    """Accuracy and macro-F1 for Trainer evaluation."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
    }


class EpochMetricsCallback(TrainerCallback):
    """
    Collect train loss + validation accuracy once per epoch.

    Hugging Face logs these into `logs` during training; we keep a clean table.
    """

    def __init__(self) -> None:
        self.rows: List[Dict[str, Any]] = []
        self._current_epoch_train_loss: Optional[float] = None

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        # Training loss logs often arrive without epoch eval metrics
        if "loss" in logs and "eval_accuracy" not in logs:
            self._current_epoch_train_loss = float(logs["loss"])
        # End-of-epoch eval log
        if "eval_accuracy" in logs:
            self.rows.append(
                {
                    "epoch": float(logs.get("epoch", state.epoch or 0)),
                    "train_loss": self._current_epoch_train_loss,
                    "val_accuracy": float(logs["eval_accuracy"]),
                    "val_macro_f1": float(logs.get("eval_macro_f1", float("nan"))),
                    "val_loss": float(logs.get("eval_loss", float("nan"))),
                }
            )


def save_epoch_curves(rows: List[Dict[str, Any]], path: Path) -> None:
    """Write per-epoch train loss / val accuracy CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved epoch curves to {path}")


# ---------------------------------------------------------------------------
# Teacher logits for KD mode
# ---------------------------------------------------------------------------

def _short_split_name(split_name: str) -> str:
    """Map DatasetDict keys to M2 file-name stems (validation → val)."""
    return {"train": "train", "validation": "val", "test": "test"}[split_name]


def load_teacher_logits_for_splits(
    logits_dir: Path,
    tokenized_splits,
) -> Dict[str, Any]:
    """
    Load saved M2 teacher logits + labels and attach logits to each split.

    Files expected from M2 (same row order as the M1 tokenized splits):
      teacher_train.npy / teacher_train_labels.npy
      teacher_val.npy   / teacher_val_labels.npy
      teacher_test.npy  / teacher_test_labels.npy

    We check that:
    1) logit count matches the split size
    2) saved labels match the dataset labels (row-by-row)

    That confirms each teacher logit is paired with the correct example.
    Hard CE then uses those verified labels (same values as the dataset).
    """
    enriched = {}
    for split_name in ("train", "validation", "test"):
        short = _short_split_name(split_name)
        logits_path = logits_dir / f"teacher_{short}.npy"
        labels_path = logits_dir / f"teacher_{short}_labels.npy"

        if not logits_path.exists():
            raise FileNotFoundError(
                f"Missing teacher logits for KD: {logits_path}\n"
                "Run M2 teacher training first, or copy logits into outputs/logits/."
            )
        if not labels_path.exists():
            raise FileNotFoundError(
                f"Missing teacher labels for KD: {labels_path}\n"
                "M2 should have saved teacher_{split}_labels.npy next to the logits."
            )

        logits = np.load(logits_path).astype(np.float32)
        saved_labels = np.load(labels_path).astype(np.int64)
        ds = tokenized_splits[split_name]

        if logits.ndim != 2:
            raise ValueError(
                f"Expected 2-D logits for {split_name}, got shape {logits.shape}"
            )
        if len(ds) != len(logits):
            raise ValueError(
                f"Logits length mismatch for {split_name}: "
                f"dataset={len(ds)}, logits={len(logits)}"
            )
        if len(saved_labels) != len(logits):
            raise ValueError(
                f"Label/logit length mismatch for {split_name}: "
                f"labels={len(saved_labels)}, logits={len(logits)}"
            )

        # Row i of logits must belong to row i of the dataset
        dataset_labels = np.asarray(ds["label"], dtype=np.int64)
        if not np.array_equal(dataset_labels, saved_labels):
            n_mismatch = int(np.sum(dataset_labels != saved_labels))
            raise ValueError(
                f"Saved teacher labels do not match the {split_name} split "
                f"({n_mismatch} / {len(saved_labels)} rows differ). "
                "Do not change data splits — reload M1 indices and re-export M2 logits."
            )

        # Use the saved labels explicitly for the hard CE term
        if "label" in ds.column_names:
            ds = ds.remove_columns(["label"])
        ds = ds.add_column("label", saved_labels.tolist())

        # Store as a list of vectors so datasets can keep the column
        enriched[split_name] = ds.add_column(
            "teacher_logits",
            [row.tolist() for row in logits],
        )
        print(
            f"Attached teacher_logits to {split_name}: "
            f"shape={logits.shape}, labels verified against M2 file"
        )
    return enriched


class KDDataCollator:
    """
    Pads token fields dynamically and stacks teacher_logits into a float tensor.

    Plain DataCollatorWithPadding does not reliably batch the extra logits column.
    """

    def __init__(self, tokenizer):
        self.base = DataCollatorWithPadding(tokenizer=tokenizer)

    def __call__(self, features: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        # Copy so we do not mutate examples cached inside the dataset
        features = [dict(feature) for feature in features]
        teacher_rows = [feature.pop("teacher_logits") for feature in features]
        batch = self.base(features)
        batch["teacher_logits"] = torch.tensor(teacher_rows, dtype=torch.float32)
        return batch


class KDTrainer(Trainer):
    """
    Trainer that mixes hard CE + soft KL using precomputed teacher logits.

    Important: TrainingArguments(remove_unused_columns=False) so the
    teacher_logits column is not dropped before compute_loss.
    """

    def __init__(self, *args, temperature: float = 2.0, alpha: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.temperature = temperature
        self.alpha = alpha

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # Pop teacher targets before the student forward pass so they are never
        # fed into the model, and so they stay outside the autograd graph.
        teacher_logits = inputs.pop("teacher_logits")
        labels = inputs.pop("labels")
        outputs = model(**inputs)

        if not torch.is_tensor(teacher_logits):
            teacher_logits = torch.tensor(teacher_logits)
        # Detach + float: teacher is a fixed soft target (no gradients).
        teacher_logits = teacher_logits.to(outputs.logits.device).float().detach()

        loss = kd_loss(
            student_logits=outputs.logits,
            teacher_logits=teacher_logits,
            labels=labels,
            T=self.temperature,
            alpha=self.alpha,
        )
        return (loss, outputs) if return_outputs else loss


# ---------------------------------------------------------------------------
# Training one seed
# ---------------------------------------------------------------------------

def build_training_arguments(
    config: Dict[str, Any],
    output_dir: Path,
    warmup_steps: int,
    fp16: bool,
    use_kd: bool,
    max_steps: Optional[int] = None,
) -> TrainingArguments:
    """Create TrainingArguments for the student (best-val checkpoint)."""
    kwargs: Dict[str, Any] = dict(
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
        load_best_model_at_end=bool(config.get("load_best_model_at_end", True)),
        metric_for_best_model=str(config.get("metric_for_best_model", "eval_accuracy")),
        greater_is_better=bool(config.get("greater_is_better", True)),
        fp16=fp16,
        logging_strategy="epoch",
        report_to=[],
        seed=int(config.get("_active_seed", config["seed"])),
        # KD needs the extra teacher_logits column kept in the batch
        remove_unused_columns=not use_kd,
        save_total_limit=2,
    )
    # Optional short run for local smoke tests (do not use for real results)
    if max_steps is not None and max_steps > 0:
        kwargs["max_steps"] = int(max_steps)
        kwargs["eval_strategy"] = "steps"
        kwargs["save_strategy"] = "steps"
        kwargs["eval_steps"] = max(1, int(max_steps))
        kwargs["save_steps"] = max(1, int(max_steps))
        kwargs["logging_strategy"] = "steps"
        kwargs["logging_steps"] = 1
    return TrainingArguments(**kwargs)


def evaluate_and_save_predictions(
    trainer: Trainer,
    dataset,
    split_name: str,
    results_dir: Path,
    file_prefix: str,
) -> Dict[str, float]:
    """Run predict(), save preds/labels/logits, return accuracy + macro-F1."""
    pred_out = trainer.predict(dataset)
    logits = np.asarray(pred_out.predictions)
    labels = np.asarray(pred_out.label_ids)
    preds = np.argmax(logits, axis=-1)

    results_dir.mkdir(parents=True, exist_ok=True)
    np.save(results_dir / f"{file_prefix}_{split_name}_logits.npy", logits.astype(np.float32))
    np.save(results_dir / f"{file_prefix}_{split_name}_preds.npy", preds.astype(np.int64))
    np.save(results_dir / f"{file_prefix}_{split_name}_labels.npy", labels.astype(np.int64))

    metrics = {
        "split": split_name,
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_f1": float(f1_score(labels, preds, average="macro")),
        "n_examples": int(len(labels)),
    }
    print(
        f"  {split_name}: accuracy={metrics['accuracy']:.4f}, "
        f"macro_f1={metrics['macro_f1']:.4f}"
    )
    return metrics


def train_one_student(
    config: Dict[str, Any],
    seed: int,
    use_kd: bool,
    temperature: float,
    alpha: float,
    tokenized_splits,
    tokenizer,
    data_collator,
    max_steps: Optional[int] = None,
    logits_dir: Optional[Path] = None,
    label_fraction: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Train one student seed end-to-end and save checkpoint + metrics.

    Hard-label and KD share the same architecture, data, epochs, LR, batch size,
    warmup, and best-val selection. KD only adds the soft teacher signal.

    M6 note:
        If label_fraction is set, ONLY the train split is subsetted. Validation
        and test stay the full M1 sets. Soft labels still come from the teacher
        trained on the FULL training data (M2 logits).

    Returns a summary dict for the results table.
    """
    set_seed(seed)
    config = dict(config)
    config["_active_seed"] = seed

    active_fraction: Optional[float] = None
    if label_fraction is not None:
        active_fraction = normalize_label_fraction(label_fraction)

    tag = run_tag(use_kd, temperature, alpha, label_fraction=active_fraction)
    run_dir = resolve_path(config["output_dir"]) / tag / f"seed_{seed}"
    results_dir = resolve_path(config["results_dir"])
    file_prefix = f"student_{tag}_seed{seed}"

    print("\n" + "=" * 60)
    print(f"Student run: mode={'KD' if use_kd else 'hard-label'}, seed={seed}")
    if use_kd:
        print(f"  T={temperature}, alpha={alpha}")
    if active_fraction is not None:
        print(f"  label_fraction={active_fraction:.2f}")
        print(
            "  NOTE: teacher soft labels are from the FULL-data teacher (M2), "
            "even when the student sees a scarce train subset."
        )
    print(f"  output: {run_dir}")
    print("=" * 60)

    # 1) Optionally attach FULL-split teacher logits first (KD only).
    # 2) Then apply the same fixed train subset for hard and KD.
    splits = tokenized_splits
    if use_kd:
        active_logits_dir = (
            Path(logits_dir) if logits_dir is not None else resolve_path(config["logits_dir"])
        )
        if not active_logits_dir.is_absolute():
            active_logits_dir = resolve_path(str(active_logits_dir))
        print(f"  logits_dir: {active_logits_dir}")
        splits = load_teacher_logits_for_splits(active_logits_dir, tokenized_splits)

    subset_indices_path = ""
    n_train_full = len(splits["train"])
    n_train_used = n_train_full
    if active_fraction is not None:
        subset_seed = int(config.get("scarcity_subset_seed", config.get("data_seed", 42)))
        indices_dir = resolve_path(
            str(config.get("scarcity_indices_dir", "outputs/data/scarcity"))
        )
        splits, _indices, indices_path = apply_train_label_fraction(
            splits=splits,
            label_fraction=active_fraction,
            subset_seed=subset_seed,
            indices_dir=indices_dir,
        )
        subset_indices_path = str(indices_path)
        n_train_used = len(splits["train"])

    model = load_student_model(
        model_name=str(config["model_name"]),
        num_labels=int(config["num_labels"]),
    )
    total_params, trainable_params = count_parameters(model)
    print(f"Parameters: total={total_params:,}, trainable={trainable_params:,}")

    n_train = len(splits["train"])
    warmup_steps = compute_warmup_steps(
        n_train=n_train,
        batch_size=int(config["batch_size"]),
        epochs=int(config["epochs"]),
        warmup_ratio=float(config["warmup_ratio"]),
    )
    fp16 = use_fp16(bool(config.get("fp16", True)))
    args = build_training_arguments(
        config, run_dir, warmup_steps, fp16, use_kd, max_steps=max_steps
    )

    # Hard-label uses the normal padding collator; KD needs logits stacked too
    active_collator = KDDataCollator(tokenizer) if use_kd else data_collator

    epoch_cb = EpochMetricsCallback()
    common_kwargs = dict(
        model=model,
        args=args,
        train_dataset=splits["train"],
        eval_dataset=splits["validation"],
        processing_class=tokenizer,
        data_collator=active_collator,
        compute_metrics=compute_clf_metrics,
        callbacks=[epoch_cb],
    )

    if use_kd:
        trainer: Trainer = KDTrainer(
            temperature=temperature,
            alpha=alpha,
            **common_kwargs,
        )
    else:
        trainer = Trainer(**common_kwargs)

    # Save run config before training
    run_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        "mode": "kd" if use_kd else "hard",
        "seed": seed,
        "temperature": temperature if use_kd else None,
        "alpha": alpha if use_kd else None,
        "label_fraction": active_fraction if active_fraction is not None else 1.0,
        "n_train_full": n_train_full,
        "n_train_used": n_train_used,
        "subset_indices_path": subset_indices_path,
        "teacher_logits_source": (
            "full_data_teacher_M2" if use_kd else "none_hard_label_only"
        ),
        "model_name": config["model_name"],
        "tokenizer_name": config.get("tokenizer_name", "bert-base-uncased"),
        "epochs": config["epochs"],
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "warmup_steps": warmup_steps,
        "fp16_used": fp16,
        "total_params": total_params,
        "selection": "best_validation_accuracy",
        "note_m6": (
            "Teacher soft labels come from the teacher trained on the FULL "
            "training set. Hard and KD share the same fixed train subset."
        ),
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, indent=2)

    print("\n=== Training ===")
    train_result = trainer.train()
    print(f"Training done. metrics={train_result.metrics}")

    # Save best model (Trainer already reloaded best if load_best_model_at_end)
    trainer.save_model(str(run_dir))
    tokenizer.save_pretrained(str(run_dir))
    print(f"Saved student checkpoint to {run_dir}")

    # Per-epoch curves
    curves_path = results_dir / f"{file_prefix}_curves.csv"
    save_epoch_curves(epoch_cb.rows, curves_path)

    # Eval + predictions (validation for monitoring, test for final report only)
    print("\n=== Evaluation ===")
    val_metrics = evaluate_and_save_predictions(
        trainer, splits["validation"], "validation", results_dir, file_prefix
    )
    test_metrics = evaluate_and_save_predictions(
        trainer, splits["test"], "test", results_dir, file_prefix
    )

    summary = {
        "mode": "kd" if use_kd else "hard",
        "seed": seed,
        "temperature": temperature if use_kd else "",
        "alpha": alpha if use_kd else "",
        "label_fraction": active_fraction if active_fraction is not None else 1.0,
        "n_train_full": n_train_full,
        "n_train_used": n_train_used,
        "subset_indices_path": subset_indices_path,
        "val_accuracy": val_metrics["accuracy"],
        "val_macro_f1": val_metrics["macro_f1"],
        "test_accuracy": test_metrics["accuracy"],
        "test_macro_f1": test_metrics["macro_f1"],
        "total_params": total_params,
        "checkpoint": str(run_dir),
        "curves_csv": str(curves_path),
        "teacher_logits_source": (
            "full_data_teacher_M2" if use_kd else "none_hard_label_only"
        ),
    }
    return summary


def append_results_row(results_dir: Path, filename: str, row: Dict[str, Any]) -> Path:
    """Append one seed's metrics to a shared CSV (create if missing)."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / filename
    df_new = pd.DataFrame([row])
    if path.exists():
        df_old = pd.read_csv(path)
        df = pd.concat([df_old, df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(path, index=False)
    print(f"Updated results table: {path}")
    return path


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def parse_seeds(seeds_arg: Optional[str], config: Dict[str, Any], seed_arg: Optional[int]) -> List[int]:
    """
    Decide which seeds to run.

    Priority:
    1) --seed N  → just that seed
    2) --seeds 0,1,2
    3) config['seeds']
    """
    if seed_arg is not None:
        return [int(seed_arg)]
    if seeds_arg:
        return [int(x.strip()) for x in seeds_arg.split(",") if x.strip() != ""]
    if "seeds" in config and config["seeds"] is not None:
        return [int(s) for s in config["seeds"]]
    return [int(config.get("seed", 0))]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train hard-label or KD student (same architecture)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "student.yaml"),
        help="Path to student.yaml",
    )
    parser.add_argument(
        "--kd",
        action="store_true",
        help="Enable knowledge distillation (needs M2 teacher logits).",
    )
    parser.add_argument(
        "--T",
        type=float,
        default=None,
        help="Distillation temperature (default from config).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=None,
        help="CE vs KD mix weight (default from config).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Train a single seed (e.g. 0).",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Comma-separated seeds, e.g. 0,1,2",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Optional short run for smoke tests only (not for real results).",
    )
    parser.add_argument(
        "--logits_dir",
        type=str,
        default=None,
        help="Override config logits_dir (folder with teacher_*.npy from M2).",
    )
    parser.add_argument(
        "--label_fraction",
        type=float,
        default=None,
        help=(
            "M6: fraction of training labels to keep. "
            "Allowed: 0.01, 0.10, 1.00. "
            "Hard and KD must use the same fraction so they share one fixed subset."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))

    use_kd = bool(args.kd)
    temperature = float(args.T if args.T is not None else config.get("temperature", 2.0))
    alpha = float(args.alpha if args.alpha is not None else config.get("alpha", 0.5))
    seeds = parse_seeds(args.seeds, config, args.seed)
    logits_dir = Path(args.logits_dir) if args.logits_dir else None
    label_fraction = (
        normalize_label_fraction(args.label_fraction)
        if args.label_fraction is not None
        else None
    )

    device_name = (
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device_name}")
    print(f"Mode: {'KD' if use_kd else 'hard-label'}")
    print(f"Seeds: {seeds}")
    if use_kd:
        print(f"T={temperature}, alpha={alpha}")
    if label_fraction is not None:
        print(f"label_fraction={label_fraction:.2f} (M6 scarcity)")
        print(
            "Teacher soft labels (if KD): from FULL-data teacher logits (M2). "
            "Hard and KD share one fixed train subset for this fraction."
        )

    # Same SST-2 splits + bert-base-uncased tokenizer as the teacher
    print("\n=== Loading M1 data (same splits/tokenizer as teacher) ===")
    _text, tokenized_splits, tokenizer, data_collator, _report = prepare_sst2_datasets(
        seed=int(config.get("data_seed", 42)),
        val_size=int(config.get("val_size", 5000)),
        max_length=int(config["max_length"]),
        tokenizer_name=str(config.get("tokenizer_name", "bert-base-uncased")),
    )

    summaries: List[Dict[str, Any]] = []
    for seed in seeds:
        summary = train_one_student(
            config=config,
            seed=seed,
            use_kd=use_kd,
            temperature=temperature,
            alpha=alpha,
            tokenized_splits=tokenized_splits,
            tokenizer=tokenizer,
            data_collator=data_collator,
            max_steps=args.max_steps,
            logits_dir=logits_dir,
            label_fraction=label_fraction,
        )
        summaries.append(summary)
        tag = run_tag(use_kd, temperature, alpha, label_fraction=label_fraction)
        append_results_row(
            results_dir=resolve_path(config["results_dir"]),
            filename=f"student_{tag}_metrics.csv",
            row=summary,
        )

    print("\n=== All requested student runs finished ===")
    print(pd.DataFrame(summaries).to_string(index=False))
    if use_kd:
        print("\nKD training done. Checkpoints + curves saved under outputs/.")
    else:
        print(
            "\nHard-label baseline done. "
            "For KD: add --kd --T 2 --alpha 0.5 (needs M2 logits). "
            "For scarcity: add --label_fraction 0.01|0.10|1.00."
        )


if __name__ == "__main__":
    main()
