"""
M5: Efficiency benchmark (size, latency, throughput).

Compare models under the SAME CPU conditions:

1. BERT-base teacher
2. Small BERT hard-label student
3. Small BERT KD student
4. DistilBERT reference (optional; skipped if the model cannot be loaded)

Default settings (blueprint / proposal):
- max sequence length: 128
- CPU threads: 4
- warm-up runs: 20
- timed runs: 200
- batch sizes: 1 and 32

Results are written to:
    outputs/results/efficiency.csv

Run on your local Mac (CPU), not Colab GPU:

    python src/benchmark.py

Optional quick smoke check (fewer timed runs):

    python src/benchmark.py --quick

Metric glossary (simple language)
---------------------------------
- total_params: how many numbers the model stores (bigger ≈ heavier).
- disk_size_mb: how much space the saved weights take on disk.
- latency: how long one forward pass takes (milliseconds). Lower is faster.
- median latency: the middle timing — a typical “usual” speed.
- p95 latency: 95% of runs were this fast or faster (catches slow spikes).
- throughput (batch 32): how many examples per second at batch size 32.
- compression_ratio: teacher_params / this_model_params (e.g. 10 ≈ 10× smaller).
- speedup: teacher_latency / this_latency (e.g. 2 ≈ twice as fast).
- accuracy_retention: this_test_acc / teacher_test_acc (1.0 = same as teacher).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from transformers import AutoModelForSequenceClassification

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from metrics import retention_ratio  # noqa: E402
from models import count_parameters  # noqa: E402
from train_student import run_tag  # noqa: E402


# ---------------------------------------------------------------------------
# Defaults (keep identical for every model)
# ---------------------------------------------------------------------------

DEFAULT_MAX_LENGTH = 128
DEFAULT_CPU_THREADS = 4
DEFAULT_WARMUP_RUNS = 20
DEFAULT_TIMED_RUNS = 200
DEFAULT_BATCH_SIZES = (1, 32)
DEFAULT_DISTILBERT = "distilbert-base-uncased"


# ---------------------------------------------------------------------------
# Path / config helpers
# ---------------------------------------------------------------------------

def resolve_path(maybe_relative: str) -> Path:
    """Resolve a path against the project root."""
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML config file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_weight_files(directory: Path) -> List[Path]:
    """
    Find model weight files in a Hugging Face checkpoint folder.

    We count only the model weights (not optimizer / trainer state),
    because those are what you need for inference.
    """
    names = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
    )
    found: List[Path] = []
    for name in names:
        path = directory / name
        if path.is_file():
            found.append(path)
    # Sharded safetensors: model-00001-of-00002.safetensors, etc.
    found.extend(sorted(directory.glob("model-*.safetensors")))
    # Deduplicate while keeping order
    unique: List[Path] = []
    seen = set()
    for path in found:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def directory_weight_size_bytes(directory: Path) -> int:
    """Total bytes of model weight files in a checkpoint directory."""
    files = find_weight_files(directory)
    if not files:
        raise FileNotFoundError(
            f"No model weight files found in {directory}. "
            "Expected model.safetensors or pytorch_model.bin."
        )
    total = 0
    for path in files:
        # Index JSON is tiny metadata; still include if present.
        if path.name.endswith(".index.json"):
            # Sum shards listed by the index when possible
            try:
                with open(path, "r", encoding="utf-8") as f:
                    index = json.load(f)
                shard_names = set(index.get("weight_map", {}).values())
                for shard in shard_names:
                    shard_path = directory / shard
                    if shard_path.is_file():
                        total += shard_path.stat().st_size
                continue
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        total += path.stat().st_size
    return int(total)


def bytes_to_mb(num_bytes: int) -> float:
    """Convert bytes to megabytes (decimal MB = 1e6 bytes)."""
    return float(num_bytes) / 1_000_000.0


# ---------------------------------------------------------------------------
# Machine info + thread pinning
# ---------------------------------------------------------------------------

def get_cpu_model() -> str:
    """Best-effort CPU model string (macOS / Linux / fallback)."""
    # macOS
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
            ).strip()
            if out:
                return out
        except (OSError, subprocess.CalledProcessError):
            pass
    # Linux
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def get_machine_info() -> Dict[str, str]:
    """Record which computer ran the benchmark (for the report)."""
    try:
        hostname = socket.gethostname()
    except OSError:
        hostname = "unknown"
    return {
        "cpu_model": get_cpu_model(),
        "machine": hostname,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }


def set_cpu_threads(num_threads: int) -> None:
    """
    Fix the CPU thread count so every model is timed fairly.

    Without this, PyTorch might use different numbers of cores for
    different runs, which would make latency numbers hard to compare.
    """
    num_threads = int(num_threads)
    os.environ["OMP_NUM_THREADS"] = str(num_threads)
    os.environ["MKL_NUM_THREADS"] = str(num_threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(num_threads)
    torch.set_num_threads(num_threads)
    # Interop threads can only be set once per process; ignore if already set.
    try:
        torch.set_num_interop_threads(max(1, min(num_threads, 4)))
    except RuntimeError:
        pass
    print(f"CPU threads fixed to {num_threads}")


# ---------------------------------------------------------------------------
# Dummy input + latency timing
# ---------------------------------------------------------------------------

def make_dummy_batch(
    batch_size: int,
    max_length: int,
    vocab_size: int = 1000,
    device: torch.device | str = "cpu",
) -> Dict[str, torch.Tensor]:
    """
    Build a fake token batch for timing.

    We use random token ids on purpose: we are measuring *speed*,
    not accuracy, so the text content does not matter.
    """
    input_ids = torch.randint(
        low=0,
        high=max(2, vocab_size),
        size=(batch_size, max_length),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.ones(
        batch_size,
        max_length,
        dtype=torch.long,
        device=device,
    )
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }


@torch.inference_mode()
def measure_latency_seconds(
    model: torch.nn.Module,
    batch: Dict[str, torch.Tensor],
    warmup_runs: int,
    timed_runs: int,
) -> np.ndarray:
    """
    Time forward passes on CPU.

    Warm-up runs are discarded (they often include one-time setup cost).
    Timed runs are kept and returned as an array of seconds.
    """
    model.eval()
    for _ in range(int(warmup_runs)):
        model(**batch)

    times = np.empty(int(timed_runs), dtype=np.float64)
    for i in range(int(timed_runs)):
        start = time.perf_counter()
        model(**batch)
        times[i] = time.perf_counter() - start
    return times


def summarize_latency(times_seconds: np.ndarray) -> Dict[str, float]:
    """Convert timed runs into median / p95 latency in milliseconds."""
    times_ms = np.asarray(times_seconds, dtype=np.float64) * 1000.0
    return {
        "latency_median_ms": float(np.median(times_ms)),
        "latency_p95_ms": float(np.percentile(times_ms, 95)),
        "latency_mean_ms": float(np.mean(times_ms)),
        "latency_std_ms": float(np.std(times_ms)),
    }


def throughput_examples_per_sec(
    batch_size: int,
    times_seconds: np.ndarray,
) -> float:
    """
    How many examples we process per second at this batch size.

    Uses the mean timed latency:
        throughput = batch_size / mean_time_seconds
    """
    mean_t = float(np.mean(times_seconds))
    if mean_t <= 0:
        return float("nan")
    return float(batch_size) / mean_t


# ---------------------------------------------------------------------------
# Disk size for an in-memory model (when no checkpoint folder exists)
# ---------------------------------------------------------------------------

def measure_model_disk_size_mb(model: torch.nn.Module) -> float:
    """
    Save weights to a temporary folder and measure disk size in MB.

    Used when we load a model from Hugging Face and do not have a local
    fine-tuned checkpoint yet (e.g. DistilBERT reference, or missing teacher).
    """
    with tempfile.TemporaryDirectory(prefix="kd_bench_") as tmp:
        tmp_dir = Path(tmp)
        model.save_pretrained(str(tmp_dir), safe_serialization=True)
        return bytes_to_mb(directory_weight_size_bytes(tmp_dir))


# ---------------------------------------------------------------------------
# Accuracy helpers (read saved metrics; never invent numbers)
# ---------------------------------------------------------------------------

def load_teacher_test_accuracy(results_dir: Path) -> Optional[float]:
    """
    Read teacher test accuracy from M2 CSV if present.

    Expected file: outputs/results/teacher_metrics.csv
    with columns: split, accuracy, ...
    """
    path = results_dir / "teacher_metrics.csv"
    if not path.is_file():
        print(f"No teacher metrics CSV at {path} — retention will be blank.")
        return None
    df = pd.read_csv(path)
    if "split" not in df.columns or "accuracy" not in df.columns:
        print(f"Unexpected teacher metrics columns in {path}")
        return None
    test_rows = df[df["split"].astype(str).str.lower() == "test"]
    if test_rows.empty:
        print(f"No test row in {path}")
        return None
    return float(test_rows.iloc[0]["accuracy"])


def load_student_test_accuracy(results_dir: Path, tag: str) -> Optional[float]:
    """
    Read student test accuracy for a run tag.

    If several seeds exist in the CSV, we use the mean (fairer summary).
    """
    path = results_dir / f"student_{tag}_metrics.csv"
    if not path.is_file():
        print(f"No student metrics CSV at {path}")
        return None
    df = pd.read_csv(path)
    if "test_accuracy" not in df.columns:
        print(f"No test_accuracy column in {path}")
        return None
    values = pd.to_numeric(df["test_accuracy"], errors="coerce").dropna()
    if values.empty:
        return None
    return float(values.mean())


def safe_retention(
    model_acc: Optional[float],
    teacher_acc: Optional[float],
) -> Optional[float]:
    """Accuracy retention, or None when either accuracy is missing."""
    if model_acc is None or teacher_acc is None:
        return None
    if teacher_acc <= 0:
        return None
    return float(retention_ratio(model_acc, teacher_acc))


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_classification_model(
    source: Path | str,
    num_labels: int = 2,
) -> Tuple[torch.nn.Module, str]:
    """
    Load a sequence-classification model from a checkpoint folder or HF id.

    Returns (model, weights_source_description).
    """
    source_str = str(source)
    print(f"Loading model from: {source_str}")
    model = AutoModelForSequenceClassification.from_pretrained(
        source_str,
        num_labels=num_labels,
    )
    model.to("cpu")
    model.eval()
    if Path(source_str).exists():
        return model, f"checkpoint:{source_str}"
    return model, f"huggingface:{source_str}"


def prefer_checkpoint_or_hf(
    checkpoint_dir: Path,
    hf_fallback: str,
    num_labels: int = 2,
) -> Tuple[torch.nn.Module, str, Optional[Path]]:
    """
    Prefer a local fine-tuned checkpoint; otherwise load the HF architecture.

    Latency/size still work with the HF weights. Accuracy retention still
    comes from saved metrics CSVs when available — we never invent accuracy.
    """
    if checkpoint_dir.is_dir() and find_weight_files(checkpoint_dir):
        model, source = load_classification_model(checkpoint_dir, num_labels)
        return model, source, checkpoint_dir
    print(
        f"Checkpoint not found at {checkpoint_dir}. "
        f"Falling back to Hugging Face id '{hf_fallback}' for size/speed only."
    )
    model, source = load_classification_model(hf_fallback, num_labels)
    return model, source, None


# ---------------------------------------------------------------------------
# Benchmark one model
# ---------------------------------------------------------------------------

def benchmark_one_model(
    *,
    display_name: str,
    role: str,
    model: torch.nn.Module,
    weights_source: str,
    checkpoint_dir: Optional[Path],
    max_length: int,
    warmup_runs: int,
    timed_runs: int,
    batch_sizes: Sequence[int],
    test_accuracy: Optional[float],
    teacher_test_accuracy: Optional[float],
    teacher_params: Optional[int],
    teacher_latency_median_ms: Optional[Dict[int, float]],
    machine_info: Dict[str, str],
    cpu_threads: int,
) -> Dict[str, Any]:
    """
    Run the full efficiency measurement for one model.

    All models must use the same max_length, thread count, warm-up, and
    timed-run counts so the comparison is fair.
    """
    print(f"\n=== Benchmarking: {display_name} ({role}) ===")

    total_params, _trainable = count_parameters(model)
    print(f"  total_params = {total_params:,}")

    if checkpoint_dir is not None and find_weight_files(checkpoint_dir):
        disk_mb = bytes_to_mb(directory_weight_size_bytes(checkpoint_dir))
        disk_note = "from_checkpoint_weights"
    else:
        disk_mb = measure_model_disk_size_mb(model)
        disk_note = "from_temp_save"
    print(f"  disk_size_mb = {disk_mb:.3f} ({disk_note})")

    vocab_size = int(getattr(model.config, "vocab_size", 1000))
    latency_by_bs: Dict[int, Dict[str, float]] = {}
    times_by_bs: Dict[int, np.ndarray] = {}

    for bs in batch_sizes:
        batch = make_dummy_batch(
            batch_size=int(bs),
            max_length=int(max_length),
            vocab_size=vocab_size,
            device="cpu",
        )
        print(
            f"  Timing batch_size={bs}: "
            f"warmup={warmup_runs}, timed={timed_runs} ..."
        )
        times = measure_latency_seconds(
            model=model,
            batch=batch,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        summary = summarize_latency(times)
        latency_by_bs[int(bs)] = summary
        times_by_bs[int(bs)] = times
        print(
            f"    median={summary['latency_median_ms']:.3f} ms, "
            f"p95={summary['latency_p95_ms']:.3f} ms"
        )

    # Throughput is defined for batch size 32 in this project
    bs32 = 32
    if bs32 in times_by_bs:
        throughput = throughput_examples_per_sec(bs32, times_by_bs[bs32])
    else:
        # If the caller used a custom batch list without 32, use the largest.
        largest = max(batch_sizes)
        throughput = throughput_examples_per_sec(
            int(largest),
            times_by_bs[int(largest)],
        )
    print(f"  throughput_bs32 ≈ {throughput:.2f} examples/sec")

    # Compression vs teacher (parameter count)
    if teacher_params is not None and total_params > 0:
        compression = float(teacher_params) / float(total_params)
    else:
        compression = 1.0 if role == "teacher" else float("nan")

    # Speed-up vs teacher (higher is better for the student)
    speedup: Dict[str, float] = {}
    for bs in batch_sizes:
        key = f"speedup_bs{bs}_vs_teacher"
        if role == "teacher":
            speedup[key] = 1.0
        elif (
            teacher_latency_median_ms is not None
            and int(bs) in teacher_latency_median_ms
            and latency_by_bs[int(bs)]["latency_median_ms"] > 0
        ):
            speedup[key] = float(
                teacher_latency_median_ms[int(bs)]
                / latency_by_bs[int(bs)]["latency_median_ms"]
            )
        else:
            speedup[key] = float("nan")

    retention = safe_retention(test_accuracy, teacher_test_accuracy)
    if role == "teacher" and test_accuracy is not None:
        retention = 1.0

    row: Dict[str, Any] = {
        "model_name": display_name,
        "role": role,
        "weights_source": weights_source,
        "checkpoint_path": str(checkpoint_dir) if checkpoint_dir else "",
        "total_params": int(total_params),
        "disk_size_mb": float(disk_mb),
        "disk_size_note": disk_note,
        "max_length": int(max_length),
        "cpu_threads": int(cpu_threads),
        "warmup_runs": int(warmup_runs),
        "timed_runs": int(timed_runs),
        "throughput_bs32_examples_per_sec": float(throughput),
        "compression_ratio_vs_teacher": float(compression),
        "test_accuracy": (
            float(test_accuracy) if test_accuracy is not None else float("nan")
        ),
        "accuracy_retention": (
            float(retention) if retention is not None else float("nan")
        ),
        **machine_info,
    }

    for bs in batch_sizes:
        row[f"latency_bs{bs}_median_ms"] = latency_by_bs[int(bs)][
            "latency_median_ms"
        ]
        row[f"latency_bs{bs}_p95_ms"] = latency_by_bs[int(bs)]["latency_p95_ms"]
        row[f"speedup_bs{bs}_vs_teacher"] = speedup[f"speedup_bs{bs}_vs_teacher"]

    return row


# ---------------------------------------------------------------------------
# Discover default checkpoint paths
# ---------------------------------------------------------------------------

def default_teacher_checkpoint(teacher_cfg: Dict[str, Any]) -> Path:
    return resolve_path(teacher_cfg["output_dir"])


def default_student_checkpoint(
    student_cfg: Dict[str, Any],
    tag: str,
    seed: int,
) -> Path:
    return resolve_path(student_cfg["output_dir"]) / tag / f"seed_{seed}"


def default_kd_tag(student_cfg: Dict[str, Any]) -> str:
    """Use best-known KD setting from config defaults (T=2, alpha=0.5)."""
    temperature = float(student_cfg.get("temperature", 2.0))
    alpha = float(student_cfg.get("alpha", 0.5))
    return run_tag(True, temperature, alpha)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def print_metric_glossary() -> None:
    """Print plain-language explanations of every reported metric."""
    print(
        """
Metric explanations (simple language)
-------------------------------------
total_params
    Count of learnable numbers in the model. Larger models need more memory.

disk_size_mb
    Size of the saved model weights on disk, in megabytes.

latency_bs1_median_ms / latency_bs32_median_ms
    Typical time (milliseconds) for one forward pass at batch size 1 or 32.
    Median = middle value of the timed runs (robust to rare slow spikes).

latency_bs1_p95_ms / latency_bs32_p95_ms
    95th-percentile latency: 95% of runs were this fast or faster.
    Useful to see “almost worst case” speed, not just the average.

throughput_bs32_examples_per_sec
    How many sentences we can process per second at batch size 32.
    Higher is better.

compression_ratio_vs_teacher
    teacher_params / this_model_params.
    Example: 10.0 means this model has about 10× fewer parameters.

speedup_bs1_vs_teacher / speedup_bs32_vs_teacher
    teacher_median_latency / this_median_latency at the same batch size.
    Example: 2.0 means about twice as fast as the teacher.

test_accuracy
    Accuracy on the held-out test split, read from saved metrics CSVs.
    Blank/NaN means we have no saved accuracy for that model yet.

accuracy_retention
    this_test_accuracy / teacher_test_accuracy.
    Example: 0.95 means the model keeps about 95% of the teacher’s accuracy.

cpu_model / machine / platform
    Which computer and CPU ran this benchmark (needed for a fair report).
"""
    )


def run_benchmark(args: argparse.Namespace) -> Path:
    """Benchmark all requested models and save efficiency.csv."""
    teacher_cfg = load_yaml(resolve_path(args.teacher_config))
    student_cfg = load_yaml(resolve_path(args.student_config))
    results_dir = resolve_path(
        args.results_dir
        if args.results_dir
        else student_cfg.get("results_dir", "outputs/results")
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    max_length = int(args.max_length)
    cpu_threads = int(args.cpu_threads)
    warmup_runs = int(args.warmup_runs)
    timed_runs = int(args.timed_runs)
    if args.quick:
        # Fast local smoke check — still uses the same measurement code path.
        warmup_runs = min(warmup_runs, 2)
        timed_runs = min(timed_runs, 5)
        print(
            f"QUICK mode: warmup={warmup_runs}, timed={timed_runs} "
            "(not for the final report)"
        )

    set_cpu_threads(cpu_threads)
    # Force CPU for a fair laptop-style latency comparison
    if torch.cuda.is_available():
        print("CUDA is available, but M5 latency is measured on CPU by design.")

    machine_info = get_machine_info()
    print("Machine info:")
    for key, value in machine_info.items():
        print(f"  {key}: {value}")

    teacher_acc = load_teacher_test_accuracy(results_dir)
    hard_tag = "hard"
    kd_tag = args.kd_tag or default_kd_tag(student_cfg)
    hard_acc = load_student_test_accuracy(results_dir, hard_tag)
    kd_acc = load_student_test_accuracy(results_dir, kd_tag)

    num_labels = int(student_cfg.get("num_labels", 2))
    seed = int(args.seed)

    teacher_ckpt = (
        resolve_path(args.teacher_checkpoint)
        if args.teacher_checkpoint
        else default_teacher_checkpoint(teacher_cfg)
    )
    hard_ckpt = (
        resolve_path(args.hard_checkpoint)
        if args.hard_checkpoint
        else default_student_checkpoint(student_cfg, hard_tag, seed)
    )
    kd_ckpt = (
        resolve_path(args.kd_checkpoint)
        if args.kd_checkpoint
        else default_student_checkpoint(student_cfg, kd_tag, seed)
    )

    rows: List[Dict[str, Any]] = []
    teacher_params: Optional[int] = None
    teacher_latency_median_ms: Dict[int, float] = {}

    # ------------------------------------------------------------------
    # 1) Teacher
    # ------------------------------------------------------------------
    teacher_model, teacher_source, teacher_dir = prefer_checkpoint_or_hf(
        checkpoint_dir=teacher_ckpt,
        hf_fallback=str(teacher_cfg["model_name"]),
        num_labels=num_labels,
    )
    teacher_row = benchmark_one_model(
        display_name=str(teacher_cfg["model_name"]),
        role="teacher",
        model=teacher_model,
        weights_source=teacher_source,
        checkpoint_dir=teacher_dir,
        max_length=max_length,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        batch_sizes=DEFAULT_BATCH_SIZES,
        test_accuracy=teacher_acc,
        teacher_test_accuracy=teacher_acc,
        teacher_params=None,
        teacher_latency_median_ms=None,
        machine_info=machine_info,
        cpu_threads=cpu_threads,
    )
    teacher_params = int(teacher_row["total_params"])
    teacher_latency_median_ms = {
        1: float(teacher_row["latency_bs1_median_ms"]),
        32: float(teacher_row["latency_bs32_median_ms"]),
    }
    # Fill compression / speedup for the teacher row itself
    teacher_row["compression_ratio_vs_teacher"] = 1.0
    teacher_row["speedup_bs1_vs_teacher"] = 1.0
    teacher_row["speedup_bs32_vs_teacher"] = 1.0
    rows.append(teacher_row)
    del teacher_model

    # ------------------------------------------------------------------
    # 2) Hard-label student
    # ------------------------------------------------------------------
    hard_model, hard_source, hard_dir = prefer_checkpoint_or_hf(
        checkpoint_dir=hard_ckpt,
        hf_fallback=str(student_cfg["model_name"]),
        num_labels=num_labels,
    )
    rows.append(
        benchmark_one_model(
            display_name=f"{student_cfg['model_name']} (hard)",
            role="hard_student",
            model=hard_model,
            weights_source=hard_source,
            checkpoint_dir=hard_dir,
            max_length=max_length,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            batch_sizes=DEFAULT_BATCH_SIZES,
            test_accuracy=hard_acc,
            teacher_test_accuracy=teacher_acc,
            teacher_params=teacher_params,
            teacher_latency_median_ms=teacher_latency_median_ms,
            machine_info=machine_info,
            cpu_threads=cpu_threads,
        )
    )
    del hard_model

    # ------------------------------------------------------------------
    # 3) KD student
    # ------------------------------------------------------------------
    kd_model, kd_source, kd_dir = prefer_checkpoint_or_hf(
        checkpoint_dir=kd_ckpt,
        hf_fallback=str(student_cfg["model_name"]),
        num_labels=num_labels,
    )
    rows.append(
        benchmark_one_model(
            display_name=f"{student_cfg['model_name']} (KD {kd_tag})",
            role="kd_student",
            model=kd_model,
            weights_source=kd_source,
            checkpoint_dir=kd_dir,
            max_length=max_length,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
            batch_sizes=DEFAULT_BATCH_SIZES,
            test_accuracy=kd_acc,
            teacher_test_accuracy=teacher_acc,
            teacher_params=teacher_params,
            teacher_latency_median_ms=teacher_latency_median_ms,
            machine_info=machine_info,
            cpu_threads=cpu_threads,
        )
    )
    del kd_model

    # ------------------------------------------------------------------
    # 4) DistilBERT reference (optional)
    # ------------------------------------------------------------------
    if not args.skip_distilbert:
        distil_name = args.distilbert_model
        distil_ckpt = (
            resolve_path(args.distilbert_checkpoint)
            if args.distilbert_checkpoint
            else None
        )
        try:
            if distil_ckpt is not None and distil_ckpt.is_dir():
                distil_model, distil_source = load_classification_model(
                    distil_ckpt,
                    num_labels=num_labels,
                )
                distil_dir: Optional[Path] = distil_ckpt
            else:
                distil_model, distil_source = load_classification_model(
                    distil_name,
                    num_labels=num_labels,
                )
                distil_dir = None
            # DistilBERT is a public reference; we usually do not have our own
            # fine-tuned SST-2 accuracy unless a checkpoint+metrics exist.
            distil_acc = None
            distil_metrics = results_dir / "distilbert_metrics.csv"
            if distil_metrics.is_file():
                distil_acc = load_student_test_accuracy(results_dir, "distilbert")
                # Fallback: allow a simple teacher-style CSV with split/accuracy
                if distil_acc is None:
                    df = pd.read_csv(distil_metrics)
                    if "accuracy" in df.columns:
                        if "split" in df.columns:
                            test_rows = df[
                                df["split"].astype(str).str.lower() == "test"
                            ]
                            if not test_rows.empty:
                                distil_acc = float(test_rows.iloc[0]["accuracy"])
                        else:
                            distil_acc = float(df["accuracy"].iloc[0])

            rows.append(
                benchmark_one_model(
                    display_name=distil_name,
                    role="distilbert_ref",
                    model=distil_model,
                    weights_source=distil_source,
                    checkpoint_dir=distil_dir,
                    max_length=max_length,
                    warmup_runs=warmup_runs,
                    timed_runs=timed_runs,
                    batch_sizes=DEFAULT_BATCH_SIZES,
                    test_accuracy=distil_acc,
                    teacher_test_accuracy=teacher_acc,
                    teacher_params=teacher_params,
                    teacher_latency_median_ms=teacher_latency_median_ms,
                    machine_info=machine_info,
                    cpu_threads=cpu_threads,
                )
            )
            del distil_model
        except Exception as exc:  # noqa: BLE001 - optional reference
            print(
                f"DistilBERT reference skipped (could not load '{distil_name}'): "
                f"{exc}"
            )
    else:
        print("Skipping DistilBERT reference (--skip_distilbert).")

    # ------------------------------------------------------------------
    # Save CSV
    # ------------------------------------------------------------------
    out_path = results_dir / "efficiency.csv"
    df = pd.DataFrame(rows)
    # Stable column order for the report
    preferred_cols = [
        "model_name",
        "role",
        "total_params",
        "disk_size_mb",
        "latency_bs1_median_ms",
        "latency_bs1_p95_ms",
        "latency_bs32_median_ms",
        "latency_bs32_p95_ms",
        "throughput_bs32_examples_per_sec",
        "compression_ratio_vs_teacher",
        "speedup_bs1_vs_teacher",
        "speedup_bs32_vs_teacher",
        "test_accuracy",
        "accuracy_retention",
        "max_length",
        "cpu_threads",
        "warmup_runs",
        "timed_runs",
        "weights_source",
        "checkpoint_path",
        "disk_size_note",
        "cpu_model",
        "machine",
        "platform",
        "python_version",
        "torch_version",
    ]
    ordered = [c for c in preferred_cols if c in df.columns] + [
        c for c in df.columns if c not in preferred_cols
    ]
    df = df[ordered]
    df.to_csv(out_path, index=False)

    print(f"\nSaved efficiency table to {out_path}")
    print(df.to_string(index=False))
    print_metric_glossary()

    # Also save a small JSON with machine + settings for the report appendix
    meta_path = results_dir / "efficiency_run_meta.json"
    meta = {
        "settings": {
            "max_length": max_length,
            "cpu_threads": cpu_threads,
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "batch_sizes": list(DEFAULT_BATCH_SIZES),
            "quick": bool(args.quick),
            "kd_tag": kd_tag,
            "seed": seed,
        },
        "machine": machine_info,
        "output_csv": str(out_path),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved run metadata to {meta_path}")
    return out_path


def parse_args() -> argparse.Namespace:
    """CLI for the M5 efficiency benchmark."""
    parser = argparse.ArgumentParser(
        description="M5: CPU efficiency benchmark (size, latency, throughput)."
    )
    parser.add_argument(
        "--teacher_config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "teacher.yaml"),
        help="Teacher YAML (for model name + checkpoint folder).",
    )
    parser.add_argument(
        "--student_config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "student.yaml"),
        help="Student YAML (for model name + checkpoint folder).",
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="",
        help="Where to read metrics CSVs and write efficiency.csv.",
    )
    parser.add_argument(
        "--teacher_checkpoint",
        type=str,
        default="",
        help="Optional path to fine-tuned teacher checkpoint folder.",
    )
    parser.add_argument(
        "--hard_checkpoint",
        type=str,
        default="",
        help="Optional path to hard-label student checkpoint folder.",
    )
    parser.add_argument(
        "--kd_checkpoint",
        type=str,
        default="",
        help="Optional path to KD student checkpoint folder.",
    )
    parser.add_argument(
        "--kd_tag",
        type=str,
        default="",
        help="KD run tag (default: kd_T{temp}_a{alpha} from student.yaml).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Which student seed checkpoint to load for latency (default 0).",
    )
    parser.add_argument(
        "--distilbert_model",
        type=str,
        default=DEFAULT_DISTILBERT,
        help="Hugging Face id for the DistilBERT reference model.",
    )
    parser.add_argument(
        "--distilbert_checkpoint",
        type=str,
        default="",
        help="Optional local DistilBERT checkpoint folder.",
    )
    parser.add_argument(
        "--skip_distilbert",
        action="store_true",
        help="Do not benchmark DistilBERT.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Maximum sequence length for dummy inputs (default 128).",
    )
    parser.add_argument(
        "--cpu_threads",
        type=int,
        default=DEFAULT_CPU_THREADS,
        help="Fixed PyTorch/OMP thread count (default 4).",
    )
    parser.add_argument(
        "--warmup_runs",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help="Warm-up forward passes discarded before timing (default 20).",
    )
    parser.add_argument(
        "--timed_runs",
        type=int,
        default=DEFAULT_TIMED_RUNS,
        help="Number of timed forward passes (default 200).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke mode with fewer runs (not for the final report table).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_benchmark(args)


if __name__ == "__main__":
    main()
