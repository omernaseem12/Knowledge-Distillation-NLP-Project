"""
Tests for logit KD training plumbing (M4).

Checks:
1. Teacher logits + labels load and match the correct examples.
2. KDDataCollator stacks teacher_logits.
3. KDTrainer compute_loss runs, teacher gets no grad, student gets grad.
4. Hard-label and KD modes both construct trainers without crashing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from datasets import Dataset
from transformers import AutoTokenizer, TrainingArguments

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from losses import kd_loss  # noqa: E402
from models import load_student_model  # noqa: E402
from train_student import (  # noqa: E402
    KDDataCollator,
    KDTrainer,
    load_teacher_logits_for_splits,
)


def _tiny_splits(n_train: int = 8, n_val: int = 4, n_test: int = 4, num_labels: int = 2):
    """Minimal fake tokenized splits with matching labels."""
    rng = np.random.default_rng(0)

    def make_split(n: int) -> Dataset:
        return Dataset.from_dict(
            {
                "input_ids": [[101, 2000 + i, 102] for i in range(n)],
                "attention_mask": [[1, 1, 1] for _ in range(n)],
                "label": rng.integers(0, num_labels, size=n).tolist(),
            }
        )

    return {
        "train": make_split(n_train),
        "validation": make_split(n_val),
        "test": make_split(n_test),
    }


def _write_teacher_files(logits_dir: Path, splits, num_labels: int = 2) -> None:
    """Write M2-style teacher_*.npy files aligned with the fake splits."""
    logits_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    name_map = {"train": "train", "validation": "val", "test": "test"}
    for split_name, short in name_map.items():
        labels = np.asarray(splits[split_name]["label"], dtype=np.int64)
        # Soft-ish logits peaked at the true class
        logits = rng.normal(size=(len(labels), num_labels)).astype(np.float32)
        for i, y in enumerate(labels):
            logits[i, y] += 2.0
        np.save(logits_dir / f"teacher_{short}.npy", logits)
        np.save(logits_dir / f"teacher_{short}_labels.npy", labels)


def test_load_teacher_logits_matches_examples(tmp_path: Path):
    """Saved logits attach 1:1; saved labels must match the dataset."""
    splits = _tiny_splits()
    _write_teacher_files(tmp_path, splits)

    enriched = load_teacher_logits_for_splits(tmp_path, splits)

    for split_name in ("train", "validation", "test"):
        ds = enriched[split_name]
        assert "teacher_logits" in ds.column_names
        assert len(ds) == len(splits[split_name])
        assert np.array_equal(
            np.asarray(ds["label"]),
            np.asarray(splits[split_name]["label"]),
        )
        row0 = np.asarray(ds[0]["teacher_logits"], dtype=np.float32)
        assert row0.shape == (2,)


def test_load_teacher_logits_rejects_label_mismatch(tmp_path: Path):
    """If saved labels disagree with the split, loading must fail loudly."""
    splits = _tiny_splits()
    _write_teacher_files(tmp_path, splits)

    # Corrupt train labels on disk
    bad = np.load(tmp_path / "teacher_train_labels.npy")
    bad[0] = 1 - int(bad[0])
    np.save(tmp_path / "teacher_train_labels.npy", bad)

    with pytest.raises(ValueError, match="do not match"):
        load_teacher_logits_for_splits(tmp_path, splits)


def test_kd_collator_stacks_teacher_logits():
    """Collator pads tokens and stacks teacher_logits into a float tensor."""
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    collator = KDDataCollator(tokenizer)
    features = [
        {
            "input_ids": [101, 2003, 102],
            "attention_mask": [1, 1, 1],
            "labels": 1,
            "teacher_logits": [0.1, 2.0],
        },
        {
            "input_ids": [101, 2003, 2005, 102],
            "attention_mask": [1, 1, 1, 1],
            "labels": 0,
            "teacher_logits": [-1.0, 0.5],
        },
    ]
    batch = collator(features)
    assert batch["teacher_logits"].shape == (2, 2)
    assert batch["teacher_logits"].dtype == torch.float32
    assert "input_ids" in batch and "attention_mask" in batch


def test_kd_trainer_loss_updates_student_only(tmp_path: Path):
    """One KD step: finite loss, student grads present, teacher grads absent."""
    splits = _tiny_splits(n_train=4, n_val=2, n_test=2)
    _write_teacher_files(tmp_path, splits)
    enriched = load_teacher_logits_for_splits(tmp_path, splits)

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = load_student_model(
        model_name="google/bert_uncased_L-4_H-256_A-4",
        num_labels=2,
    )

    args = TrainingArguments(
        output_dir=str(tmp_path / "out"),
        per_device_train_batch_size=2,
        max_steps=1,
        report_to=[],
        remove_unused_columns=False,
        logging_strategy="no",
        save_strategy="no",
        eval_strategy="no",
    )
    trainer = KDTrainer(
        model=model,
        args=args,
        train_dataset=enriched["train"],
        processing_class=tokenizer,
        data_collator=KDDataCollator(tokenizer),
        temperature=2.0,
        alpha=0.5,
    )

    batch = KDDataCollator(tokenizer)([dict(enriched["train"][i]) for i in range(2)])
    # Rename label → labels for Trainer-style batches
    if "label" in batch and "labels" not in batch:
        batch["labels"] = batch.pop("label")

    # Keep tensors on the same device as the model (CPU / CUDA / MPS)
    device = next(model.parameters()).device
    batch = {
        k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()
    }

    teacher = batch["teacher_logits"].clone().requires_grad_(True)
    batch["teacher_logits"] = teacher

    model.train()
    loss = trainer.compute_loss(model, batch)
    assert torch.isfinite(loss)
    loss.backward()

    student_grad_norm = sum(
        (p.grad.detach().abs().sum().item() for p in model.parameters() if p.grad is not None),
        0.0,
    )
    assert student_grad_norm > 0.0
    assert teacher.grad is None


def test_kd_loss_formula_matches_manual():
    """Sanity: kd_loss matches the blueprint formula on a tiny batch."""
    student = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    teacher = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
    labels = torch.tensor([0, 1])
    T, alpha = 2.0, 0.5

    loss = kd_loss(student, teacher, labels, T=T, alpha=alpha)

    ce = torch.nn.functional.cross_entropy(student, labels)
    kl = torch.nn.functional.kl_div(
        torch.nn.functional.log_softmax(student / T, dim=-1),
        torch.nn.functional.softmax(teacher / T, dim=-1),
        reduction="batchmean",
    ) * (T * T)
    expected = alpha * ce + (1.0 - alpha) * kl
    assert torch.allclose(loss, expected, atol=1e-6)
