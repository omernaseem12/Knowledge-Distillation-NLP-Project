"""
Unit tests for M5 efficiency helpers (no multi-minute full benchmark).

These checks use a tiny fake model so tests stay fast and offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark import (  # noqa: E402
    bytes_to_mb,
    directory_weight_size_bytes,
    make_dummy_batch,
    measure_latency_seconds,
    measure_model_disk_size_mb,
    safe_retention,
    summarize_latency,
    throughput_examples_per_sec,
)
from models import count_parameters  # noqa: E402


class TinyClassifier(nn.Module):
    """Tiny stand-in for a HF classifier (fast CPU timing tests)."""

    def __init__(self, vocab_size: int = 50, hidden: int = 8, num_labels: int = 2):
        super().__init__()
        self.config = type("Cfg", (), {"vocab_size": vocab_size})()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.fc = nn.Linear(hidden, num_labels)

    def forward(self, input_ids=None, attention_mask=None, **kwargs):
        # Mean-pool embeddings, then classify
        x = self.embed(input_ids).mean(dim=1)
        logits = self.fc(x)
        return type("Out", (), {"logits": logits})()

    def save_pretrained(self, save_directory: str, safe_serialization: bool = True):
        """Minimal save so disk-size helper can be tested without HF."""
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "pytorch_model.bin")


def test_bytes_to_mb():
    assert abs(bytes_to_mb(2_000_000) - 2.0) < 1e-9


def test_summarize_latency_median_and_p95():
    # 1..100 ms as seconds
    times = np.arange(1, 101, dtype=np.float64) / 1000.0
    summary = summarize_latency(times)
    assert abs(summary["latency_median_ms"] - 50.5) < 1e-6
    assert abs(summary["latency_p95_ms"] - 95.05) < 1e-6


def test_throughput_examples_per_sec():
    # 0.1 seconds per batch of 32 → 320 examples/sec
    times = np.array([0.1, 0.1, 0.1], dtype=np.float64)
    assert abs(throughput_examples_per_sec(32, times) - 320.0) < 1e-9


def test_safe_retention():
    assert abs(safe_retention(0.86, 0.93) - (0.86 / 0.93)) < 1e-9
    assert safe_retention(None, 0.93) is None
    assert safe_retention(0.86, None) is None


def test_measure_latency_returns_correct_count():
    model = TinyClassifier()
    batch = make_dummy_batch(batch_size=2, max_length=8, vocab_size=50)
    times = measure_latency_seconds(
        model=model,
        batch=batch,
        warmup_runs=1,
        timed_runs=3,
    )
    assert times.shape == (3,)
    assert np.all(times >= 0)


def test_count_parameters_and_disk_size(tmp_path: Path):
    model = TinyClassifier()
    total, trainable = count_parameters(model)
    assert total > 0
    assert total == trainable

    # Save weights and measure folder size
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    torch.save(model.state_dict(), ckpt / "pytorch_model.bin")
    size_bytes = directory_weight_size_bytes(ckpt)
    assert size_bytes > 0
    assert bytes_to_mb(size_bytes) > 0

    # Temp-save path used when no checkpoint exists
    disk_mb = measure_model_disk_size_mb(model)
    assert disk_mb > 0


def test_load_student_test_accuracy_mean(tmp_path: Path):
    from benchmark import load_student_test_accuracy

    results = tmp_path
    csv_path = results / "student_hard_metrics.csv"
    pd.DataFrame(
        {
            "mode": ["hard", "hard"],
            "seed": [0, 1],
            "test_accuracy": [0.80, 0.90],
        }
    ).to_csv(csv_path, index=False)
    mean_acc = load_student_test_accuracy(results, "hard")
    assert mean_acc is not None
    assert abs(mean_acc - 0.85) < 1e-9
