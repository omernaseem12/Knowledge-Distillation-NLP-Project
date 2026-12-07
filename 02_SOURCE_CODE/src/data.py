"""
M1 data pipeline for SST-2 (GLUE).

What this file does:
1. Load SST-2 from Hugging Face.
2. Hold out 5,000 examples from the official train split as validation (seed 42).
3. Use the official GLUE validation split as our test set.
4. Save fixed split indices so reruns stay identical.
5. Tokenize with bert-base-uncased (max length 128, no padding here).
6. Provide a dynamic-padding collator for later training.
7. Write class-balance and length stats to outputs/results/data_report.csv.

No model training happens here.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer, DataCollatorWithPadding, PreTrainedTokenizerBase

# ---------------------------------------------------------------------------
# Paths and defaults (match the project blueprint)
# ---------------------------------------------------------------------------

# Project root = parent of the src/ folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]

SEED = 42
VAL_SIZE = 5000
MAX_LENGTH = 128
TOKENIZER_NAME = "bert-base-uncased"

# Where we store fixed indices so splits never change between runs
SPLITS_DIR = PROJECT_ROOT / "outputs" / "data" / "splits"
TRAIN_INDICES_PATH = SPLITS_DIR / "train_indices.npy"
VAL_INDICES_PATH = SPLITS_DIR / "val_indices.npy"
SPLIT_META_PATH = SPLITS_DIR / "split_meta.json"

# Stats file for the report / later milestones
DATA_REPORT_PATH = PROJECT_ROOT / "outputs" / "results" / "data_report.csv"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def set_seed(seed: int = SEED) -> None:
    """Fix Python and NumPy random seeds for reproducible splits."""
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path) -> None:
    """Create a folder (and parents) if it does not exist yet."""
    path.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Load raw SST-2
# ---------------------------------------------------------------------------

def load_sst2_raw() -> Tuple[Dataset, Dataset]:
    """
    Load GLUE SST-2 from Hugging Face.

    Returns
    -------
    glue_train : Dataset
        Official SST-2 training split (~67k examples). We will carve validation
        out of this.
    glue_validation_as_test : Dataset
        Official SST-2 validation split (872 examples). We use this as TEST
        because GLUE test labels are hidden.
    """
    print("Loading GLUE SST-2 from Hugging Face...")
    # Newer huggingface_hub needs a namespaced dataset id.
    # "nyu-mll/glue" is the same GLUE SST-2 data as the old "glue" name.
    try:
        raw = load_dataset("nyu-mll/glue", "sst2")
    except Exception:
        # Fallback for older setups that still accept the short name
        raw = load_dataset("glue", "sst2")

    glue_train = raw["train"]
    # Blueprint: official validation = our test set
    glue_validation_as_test = raw["validation"]

    print(f"  Official train size: {len(glue_train)}")
    print(f"  Official validation (our test) size: {len(glue_validation_as_test)}")
    return glue_train, glue_validation_as_test


# ---------------------------------------------------------------------------
# Fixed train / validation indices
# ---------------------------------------------------------------------------

def create_train_val_indices(
    n_examples: int,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Shuffle indices with a fixed seed, then take `val_size` for validation.

    The rest become the training indices (~62k when n_examples ≈ 67k).
    """
    if val_size >= n_examples:
        raise ValueError(
            f"val_size ({val_size}) must be smaller than n_examples ({n_examples})."
        )

    rng = np.random.default_rng(seed)
    all_indices = np.arange(n_examples)
    rng.shuffle(all_indices)

    val_indices = np.sort(all_indices[:val_size])
    train_indices = np.sort(all_indices[val_size:])
    return train_indices, val_indices


def save_split_indices(
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    seed: int = SEED,
    val_size: int = VAL_SIZE,
) -> None:
    """Save indices + a tiny metadata file so future runs reuse the same split."""
    ensure_dir(SPLITS_DIR)
    np.save(TRAIN_INDICES_PATH, train_indices)
    np.save(VAL_INDICES_PATH, val_indices)

    meta = {
        "seed": seed,
        "val_size": val_size,
        "n_train": int(len(train_indices)),
        "n_val": int(len(val_indices)),
    }
    with open(SPLIT_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved fixed split indices to {SPLITS_DIR}")


def load_split_indices() -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    Load previously saved indices if both files exist.

    Returns None when files are missing (first run).
    """
    if TRAIN_INDICES_PATH.exists() and VAL_INDICES_PATH.exists():
        train_indices = np.load(TRAIN_INDICES_PATH)
        val_indices = np.load(VAL_INDICES_PATH)
        print(f"Loaded fixed split indices from {SPLITS_DIR}")
        return train_indices, val_indices
    return None


def get_or_create_split_indices(
    n_examples: int,
    val_size: int = VAL_SIZE,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reuse saved indices when present; otherwise create, save, and return them."""
    loaded = load_split_indices()
    if loaded is not None:
        train_indices, val_indices = loaded
        # Light sanity check so a wrong file fails early
        if len(val_indices) != val_size:
            raise ValueError(
                f"Saved val size is {len(val_indices)}, expected {val_size}. "
                f"Delete {SPLITS_DIR} if you want to rebuild the split."
            )
        return train_indices, val_indices

    print(f"Creating new train/val split (seed={seed}, val_size={val_size})...")
    train_indices, val_indices = create_train_val_indices(n_examples, val_size, seed)
    save_split_indices(train_indices, val_indices, seed=seed, val_size=val_size)
    return train_indices, val_indices


def select_by_indices(dataset: Dataset, indices: Sequence[int]) -> Dataset:
    """Return a subset of `dataset` using integer indices."""
    return dataset.select(list(indices))


def build_sst2_splits(
    glue_train: Dataset,
    glue_validation_as_test: Dataset,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
) -> DatasetDict:
    """Build the final train / validation / test DatasetDict from indices."""
    train_ds = select_by_indices(glue_train, train_indices)
    val_ds = select_by_indices(glue_train, val_indices)
    test_ds = glue_validation_as_test

    splits = DatasetDict(
        {
            "train": train_ds,
            "validation": val_ds,
            "test": test_ds,
        }
    )

    print("Split sizes:")
    for name, ds in splits.items():
        print(f"  {name}: {len(ds)}")
    return splits


# ---------------------------------------------------------------------------
# Leakage check (test must not appear in train or validation)
# ---------------------------------------------------------------------------

def check_no_test_leakage(
    train_ds: Dataset,
    val_ds: Dataset,
    test_ds: Dataset,
    text_column: str = "sentence",
) -> None:
    """
    Make sure no test sentence also appears in train or validation.

    Raises ValueError if there is any overlap.
    """
    train_texts = set(train_ds[text_column])
    val_texts = set(val_ds[text_column])
    test_texts = set(test_ds[text_column])

    overlap_train = train_texts & test_texts
    overlap_val = val_texts & test_texts

    print("Leakage check (test vs train/val):")
    print(f"  Overlap with train: {len(overlap_train)}")
    print(f"  Overlap with val:   {len(overlap_val)}")

    if overlap_train or overlap_val:
        examples = list(overlap_train | overlap_val)[:5]
        raise ValueError(
            "Test examples found in train/validation. "
            f"Example overlaps: {examples}"
        )

    # Extra check: train and our held-out val should also be disjoint by index design
    overlap_train_val = train_texts & val_texts
    if overlap_train_val:
        # Duplicate sentences can exist inside SST-2 train itself; warn only.
        print(
            f"  Note: {len(overlap_train_val)} duplicate sentence string(s) "
            "shared between train and val (possible duplicate rows in SST-2)."
        )


# ---------------------------------------------------------------------------
# Class balance and length statistics
# ---------------------------------------------------------------------------

def class_distribution(
    dataset: Dataset,
    label_column: str = "label",
) -> Dict[str, float]:
    """
    Count labels and return simple balance stats.

    SST-2 labels: 0 = negative, 1 = positive.
    """
    labels = np.array(dataset[label_column])
    n = len(labels)
    n0 = int(np.sum(labels == 0))
    n1 = int(np.sum(labels == 1))
    return {
        "n_examples": n,
        "n_label_0": n0,
        "n_label_1": n1,
        "pct_label_0": round(100.0 * n0 / n, 2) if n else 0.0,
        "pct_label_1": round(100.0 * n1 / n, 2) if n else 0.0,
    }


def word_counts(texts: List[str]) -> np.ndarray:
    """Count whitespace-separated words per sentence (rough sentence length)."""
    return np.array([len(text.split()) for text in texts], dtype=np.int32)


def token_lengths_from_ids(input_ids: Sequence[Sequence[int]]) -> np.ndarray:
    """Number of tokens per example (no padding tokens in these lists)."""
    return np.array([len(ids) for ids in input_ids], dtype=np.int32)


def summarize_lengths(lengths: np.ndarray, prefix: str) -> Dict[str, float]:
    """Mean / std / min / median / max for a length array."""
    if len(lengths) == 0:
        return {
            f"{prefix}_mean": 0.0,
            f"{prefix}_std": 0.0,
            f"{prefix}_min": 0.0,
            f"{prefix}_median": 0.0,
            f"{prefix}_max": 0.0,
        }
    return {
        f"{prefix}_mean": round(float(np.mean(lengths)), 2),
        f"{prefix}_std": round(float(np.std(lengths)), 2),
        f"{prefix}_min": float(np.min(lengths)),
        f"{prefix}_median": float(np.median(lengths)),
        f"{prefix}_max": float(np.max(lengths)),
    }


def compute_split_stats(
    name: str,
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    text_column: str = "sentence",
    max_length: int = MAX_LENGTH,
) -> Dict[str, float]:
    """
    Build one report row for a split: class balance + word/token length stats.

    Token lengths use the same tokenizer and max_length as training
    (truncation=True, no padding).
    """
    stats: Dict[str, float] = {"split": name}  # type: ignore[assignment]
    stats.update(class_distribution(dataset))

    texts = list(dataset[text_column])
    words = word_counts(texts)
    stats.update(summarize_lengths(words, "word_len"))

    # Tokenize without padding so lengths reflect real sequence size
    encoded = tokenizer(
        texts,
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    tok_lens = token_lengths_from_ids(encoded["input_ids"])
    stats.update(summarize_lengths(tok_lens, "token_len"))
    return stats


def build_data_report(
    splits: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
) -> pd.DataFrame:
    """Compute stats for train, validation, and test; return a DataFrame."""
    rows = []
    for name, ds in splits.items():
        print(f"Computing stats for split: {name}...")
        rows.append(compute_split_stats(name, ds, tokenizer, max_length=max_length))
    return pd.DataFrame(rows)


def save_data_report(report: pd.DataFrame, path: Path = DATA_REPORT_PATH) -> None:
    """Write the stats table to CSV."""
    ensure_dir(path.parent)
    report.to_csv(path, index=False)
    print(f"Saved data report to {path}")


def print_class_distributions(splits: DatasetDict) -> None:
    """Print a short class-balance summary for each split."""
    print("Class distribution:")
    for name, ds in splits.items():
        dist = class_distribution(ds)
        print(
            f"  {name}: n={dist['n_examples']}, "
            f"label0={dist['n_label_0']} ({dist['pct_label_0']}%), "
            f"label1={dist['n_label_1']} ({dist['pct_label_1']}%)"
        )


# ---------------------------------------------------------------------------
# Tokenization + dynamic padding collator
# ---------------------------------------------------------------------------

def load_tokenizer(model_name: str = TOKENIZER_NAME) -> PreTrainedTokenizerBase:
    """Load the bert-base-uncased tokenizer (shared vocab with the student)."""
    print(f"Loading tokenizer: {model_name}")
    return AutoTokenizer.from_pretrained(model_name)


def tokenize_splits(
    splits: DatasetDict,
    tokenizer: PreTrainedTokenizerBase,
    max_length: int = MAX_LENGTH,
    text_column: str = "sentence",
) -> DatasetDict:
    """
    Tokenize every split.

    Important: we do NOT pad here. Padding is done later per batch
    (dynamic padding) via DataCollatorWithPadding.
    """

    def _tokenize_batch(batch: Dict[str, List[str]]) -> Dict[str, List]:
        return tokenizer(
            batch[text_column],
            truncation=True,
            max_length=max_length,
            # padding omitted on purpose → dynamic padding during batching
        )

    print(f"Tokenizing splits (max_length={max_length}, padding=False)...")
    tokenized = splits.map(
        _tokenize_batch,
        batched=True,
        remove_columns=[text_column, "idx"] if "idx" in splits["train"].column_names else [text_column],
        desc="Tokenizing",
    )
    return tokenized


def get_data_collator(tokenizer: PreTrainedTokenizerBase) -> DataCollatorWithPadding:
    """
    Collator that pads each batch to the longest example in that batch.

    This is what the blueprint means by "dynamic padding".
    """
    return DataCollatorWithPadding(tokenizer=tokenizer)


# ---------------------------------------------------------------------------
# Main public entry point
# ---------------------------------------------------------------------------

def prepare_sst2_datasets(
    seed: int = SEED,
    val_size: int = VAL_SIZE,
    max_length: int = MAX_LENGTH,
    tokenizer_name: str = TOKENIZER_NAME,
    report_path: Path = DATA_REPORT_PATH,
) -> Tuple[DatasetDict, DatasetDict, PreTrainedTokenizerBase, DataCollatorWithPadding, pd.DataFrame]:
    """
    Run the full M1 pipeline and return everything later milestones need.

    Returns
    -------
    text_splits : DatasetDict
        Raw-text train/validation/test (before tokenization).
    tokenized_splits : DatasetDict
        Tokenized splits (no padding).
    tokenizer : PreTrainedTokenizerBase
    data_collator : DataCollatorWithPadding
        Use this in a DataLoader / Trainer for dynamic padding.
    report : pd.DataFrame
        Class balance and length statistics.
    """
    set_seed(seed)

    glue_train, glue_test = load_sst2_raw()
    train_indices, val_indices = get_or_create_split_indices(
        n_examples=len(glue_train),
        val_size=val_size,
        seed=seed,
    )

    text_splits = build_sst2_splits(
        glue_train=glue_train,
        glue_validation_as_test=glue_test,
        train_indices=train_indices,
        val_indices=val_indices,
    )

    check_no_test_leakage(
        text_splits["train"],
        text_splits["validation"],
        text_splits["test"],
    )
    print_class_distributions(text_splits)

    tokenizer = load_tokenizer(tokenizer_name)
    report = build_data_report(text_splits, tokenizer, max_length=max_length)
    save_data_report(report, report_path)
    print("\nData report:")
    print(report.to_string(index=False))

    tokenized_splits = tokenize_splits(text_splits, tokenizer, max_length=max_length)
    data_collator = get_data_collator(tokenizer)

    print("\nM1 data pipeline finished.")
    return text_splits, tokenized_splits, tokenizer, data_collator, report


def main() -> None:
    """Run the pipeline when this file is executed as a script."""
    prepare_sst2_datasets()


if __name__ == "__main__":
    main()
