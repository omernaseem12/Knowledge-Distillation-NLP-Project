#!/usr/bin/env python3
"""Read the saved submission and print the project results.

Run this from the submission folder. It does not train, download data,
or change any result file. It only checks that the saved outputs are
present and match the numbers in the report.

    python 06_DEMO/check_project.py

Numpy is optional. If it is installed, the script also checks logit
shapes and recomputes accuracy from the saved prediction files.
"""

import csv
import json
import sys
from pathlib import Path


# The script lives in 06_DEMO/, so the submission root is one folder up.
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "05_EXPERIMENTAL_RESULTS" / "results"
LOGITS = ROOT / "05_EXPERIMENTAL_RESULTS" / "logits"
FIGURES = ROOT / "05_EXPERIMENTAL_RESULTS" / "figures"
CHECKPOINTS = ROOT / "04_MODEL_CHECKPOINTS"
DATA_REPORT = ROOT / "03_DATA" / "data_report.csv"

# These are the report numbers. The script fails if a saved file disagrees.
EXPECTED = {
    "train_n": 62349,
    "val_n": 5000,
    "test_n": 872,
    "teacher_test_acc": 0.9323394495412844,
    "teacher_test_f1": 0.9323194226471041,
    "hard_test_mean": 0.8577981651376146,
    "kd_test_mean": 0.8589449541284404,
    "mcnemar_p": 0.8690499708342031,
    "temperature": 2.0,
    "alpha": 0.5,
    "best_val_acc": 0.9458,
}

CHECKS = []


def add_check(name, ok, detail):
    """Remember one pass/fail line for the final summary."""
    CHECKS.append((name, bool(ok), detail))
    mark = "OK" if ok else "FAIL"
    print(f"  [{mark}] {name}: {detail}")


def section(title):
    """Print a visible heading between parts of the demo."""
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def read_csv(path):
    """Read a CSV into a list of row dictionaries."""
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def as_float(value):
    """Turn a CSV cell into a float. Empty cells become None."""
    if value is None or str(value).strip() == "":
        return None
    return float(value)


def close(actual, expected, tol=1e-4):
    """True when two numbers are the same for our purposes."""
    return abs(actual - expected) <= tol


def pct(value):
    """Show an accuracy as a percent with two decimal places."""
    return f"{100.0 * value:.2f}%"


def print_rows(rows, columns):
    """Print a small table. columns is a list of (header, key, formatter)."""
    headers = [header for header, _, _ in columns]
    body = []
    for row in rows:
        body.append([fmt(row.get(key, "")) for _, key, fmt in columns])
    widths = [len(header) for header in headers]
    for line in body:
        for index, cell in enumerate(line):
            widths[index] = max(widths[index], len(cell))
    header_line = "  ".join(header.ljust(widths[i]) for i, header in enumerate(headers))
    print(header_line)
    print("  ".join("-" * width for width in widths))
    for line in body:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(line)))


def text(value):
    """Leave a cell as text."""
    return "" if value is None else str(value)


def show_data():
    """Print the SST-2 split sizes and class balance."""
    section("1. Data")
    print("Task: SST-2 sentiment. Label 0 = negative, label 1 = positive.")
    print("The test set is the official GLUE validation split (872 sentences).")
    print()
    if not DATA_REPORT.is_file():
        add_check("data report", False, f"missing {DATA_REPORT}")
        return
    rows = read_csv(DATA_REPORT)
    print_rows(
        rows,
        [
            ("split", "split", text),
            ("examples", "n_examples", text),
            ("negative", "n_label_0", text),
            ("positive", "n_label_1", text),
            ("mean tokens", "token_len_mean", text),
        ],
    )
    by_split = {row["split"]: int(row["n_examples"]) for row in rows}
    add_check(
        "split sizes",
        by_split.get("train") == EXPECTED["train_n"]
        and by_split.get("validation") == EXPECTED["val_n"]
        and by_split.get("test") == EXPECTED["test_n"],
        f"train {by_split.get('train')}, validation {by_split.get('validation')}, test {by_split.get('test')}",
    )


def file_mb(path):
    """File size in megabytes, or None if the file is missing."""
    if not path.is_file() or path.stat().st_size == 0:
        return None
    return path.stat().st_size / (1024 * 1024)


def show_files():
    """Confirm checkpoints, teacher logits, and figures are on disk."""
    section("2. Saved files")
    expected_files = [
        CHECKPOINTS / "teacher" / "model.safetensors",
        CHECKPOINTS / "student" / "hard" / "seed_0" / "model.safetensors",
        CHECKPOINTS / "student" / "hard" / "seed_1" / "model.safetensors",
        CHECKPOINTS / "student" / "hard" / "seed_2" / "model.safetensors",
        CHECKPOINTS / "student" / "kd_T2p0_a0p5" / "seed_0" / "model.safetensors",
        CHECKPOINTS / "student" / "kd_T2p0_a0p5" / "seed_1" / "model.safetensors",
        CHECKPOINTS / "student" / "kd_T2p0_a0p5" / "seed_2" / "model.safetensors",
        LOGITS / "teacher_train.npy",
        LOGITS / "teacher_val.npy",
        LOGITS / "teacher_test.npy",
        LOGITS / "teacher_train_labels.npy",
        LOGITS / "teacher_val_labels.npy",
        LOGITS / "teacher_test_labels.npy",
    ]
    missing = [str(path.relative_to(ROOT)) for path in expected_files if not path.is_file()]
    for path in expected_files:
        if path.suffix == ".safetensors" and path.is_file():
            print(f"  {path.relative_to(ROOT)}  ({file_mb(path):.1f} MB)")
    figures = sorted(p.name for p in FIGURES.glob("*.png"))
    print(f"  figures: {len(figures)} png files")
    for name in figures:
        print(f"    - {name}")
    add_check(
        "required files",
        not missing,
        "all present" if not missing else "missing " + ", ".join(missing),
    )


def show_teacher():
    """Print teacher train, validation, and test scores."""
    section("3. Teacher accuracy")
    path = RESULTS / "teacher_metrics.csv"
    if not path.is_file():
        add_check("teacher metrics", False, "teacher_metrics.csv is missing")
        return
    rows = read_csv(path)
    print("Model: bert-base-uncased. One fine-tuning run. Final epoch kept.")
    print()
    print_rows(
        rows,
        [
            ("split", "split", text),
            ("accuracy", "accuracy", lambda v: pct(float(v))),
            ("macro-F1", "macro_f1", lambda v: pct(float(v))),
            ("examples", "n_examples", text),
        ],
    )
    test = next(row for row in rows if row["split"] == "test")
    acc = float(test["accuracy"])
    f1 = float(test["macro_f1"])
    add_check(
        "teacher test accuracy",
        close(acc, EXPECTED["teacher_test_acc"], 1e-6)
        and close(f1, EXPECTED["teacher_test_f1"], 1e-6)
        and int(test["n_examples"]) == EXPECTED["test_n"],
        f"{pct(acc)} accuracy, {pct(f1)} macro-F1, n={test['n_examples']}",
    )


def unique_seed_rows(rows):
    """Drop repeated seed rows. The hard-label CSV was appended twice."""
    seen = set()
    unique = []
    for row in rows:
        seed = row.get("seed")
        if seed in seen:
            continue
        seen.add(seed)
        unique.append(row)
    return unique


def show_students():
    """Print hard-label and distillation students, seed by seed."""
    section("4. Student accuracy")
    print("Student: google/bert_uncased_L-4_H-256_A-4 (4 layers, hidden size 256).")
    print("Same student for hard labels and distillation. Seeds 0, 1, and 2.")
    print("Final KD setting: temperature 2, alpha 0.5. Chosen on validation only.")
    print()

    hard_path = RESULTS / "student_hard_metrics.csv"
    kd_path = RESULTS / "student_kd_T2p0_a0p5_metrics.csv"
    summary_path = RESULTS / "kd_vs_hard_seed_summary.csv"
    if not hard_path.is_file() or not kd_path.is_file() or not summary_path.is_file():
        add_check("student metrics", False, "one of the student CSV files is missing")
        return

    hard_rows = unique_seed_rows(read_csv(hard_path))
    kd_rows = unique_seed_rows(read_csv(kd_path))
    print("Hard-label student (true labels only):")
    print_rows(
        hard_rows,
        [
            ("seed", "seed", text),
            ("val acc", "val_accuracy", lambda v: pct(float(v))),
            ("test acc", "test_accuracy", lambda v: pct(float(v))),
            ("test F1", "test_macro_f1", lambda v: pct(float(v))),
        ],
    )
    print()
    print("Distillation student (T=2, alpha=0.5):")
    print_rows(
        kd_rows,
        [
            ("seed", "seed", text),
            ("val acc", "val_accuracy", lambda v: pct(float(v))),
            ("test acc", "test_accuracy", lambda v: pct(float(v))),
            ("test F1", "test_macro_f1", lambda v: pct(float(v))),
        ],
    )
    print()
    summary = read_csv(summary_path)
    print("Mean over 3 seeds:")
    print_rows(
        summary,
        [
            ("mode", "mode", text),
            ("T", "temperature", text),
            ("alpha", "alpha", text),
            ("val mean", "val_accuracy_mean", lambda v: pct(float(v))),
            ("test mean", "test_accuracy_mean", lambda v: pct(float(v))),
            ("test std", "test_accuracy_std", lambda v: f"{100.0 * float(v):.2f} pp"),
        ],
    )
    by_mode = {row["mode"]: row for row in summary}
    hard = by_mode.get("hard")
    kd = by_mode.get("kd")
    ok = (
        hard is not None
        and kd is not None
        and close(float(hard["test_accuracy_mean"]), EXPECTED["hard_test_mean"])
        and close(float(kd["test_accuracy_mean"]), EXPECTED["kd_test_mean"])
        and close(float(kd["temperature"]), EXPECTED["temperature"])
        and close(float(kd["alpha"]), EXPECTED["alpha"])
    )
    add_check(
        "hard vs KD test means",
        ok,
        f"hard {pct(float(hard['test_accuracy_mean']))}, KD {pct(float(kd['test_accuracy_mean']))}",
    )


def show_mcnemar():
    """Print the significance test. This says whether the small gap is real."""
    section("5. Did distillation beat hard labels?")
    path = RESULTS / "kd_vs_hard_mcnemar.csv"
    if not path.is_file():
        add_check("McNemar", False, "kd_vs_hard_mcnemar.csv is missing")
        return
    rows = read_csv(path)
    print("McNemar exact test on the 872 test sentences. A result is")
    print("significant only when p is below 0.05.")
    print()
    print_rows(
        rows,
        [
            ("scope", "scope", text),
            ("KD acc", "kd_accuracy", lambda v: pct(float(v))),
            ("hard acc", "hard_accuracy", lambda v: pct(float(v))),
            ("KD only", "kd_only_correct", text),
            ("hard only", "hard_only_correct", text),
            ("p-value", "pvalue", lambda v: f"{float(v):.3f}"),
            ("sig?", "significant_0_05", text),
        ],
    )
    pooled = next(row for row in rows if row["scope"] == "pooled_all_seeds")
    add_check(
        "McNemar pooled test",
        close(float(pooled["pvalue"]), EXPECTED["mcnemar_p"])
        and pooled["significant_0_05"] == "False",
        f"p={float(pooled['pvalue']):.3f}, significant={pooled['significant_0_05']}",
    )


def show_sweep():
    """Show that T and alpha were picked from validation accuracy."""
    section("6. How T and alpha were chosen")
    sweep_path = RESULTS / "kd_sweep_seed0.csv"
    best_path = RESULTS / "kd_best_config.json"
    if not sweep_path.is_file() or not best_path.is_file():
        add_check("KD sweep", False, "sweep CSV or best-config JSON is missing")
        return
    rows = read_csv(sweep_path)
    best_saved = json.loads(best_path.read_text(encoding="utf-8"))
    best_val = max(float(row["val_accuracy"]) for row in rows)
    winners = [row for row in rows if close(float(row["val_accuracy"]), best_val, 1e-8)]
    print(f"Sweep on seed 0: {len(rows)} settings. Best validation accuracy: {pct(best_val)}.")
    print("The test column was saved, but it was not used to pick the winner.")
    print()
    print_rows(
        rows,
        [
            ("T", "temperature", text),
            ("alpha", "alpha", text),
            ("val acc", "val_accuracy", lambda v: pct(float(v))),
            ("test acc (not used)", "test_accuracy", lambda v: pct(float(v))),
        ],
    )
    winner = winners[0]
    ok = (
        len(rows) == 18
        and close(float(best_saved["temperature"]), EXPECTED["temperature"])
        and close(float(best_saved["alpha"]), EXPECTED["alpha"])
        and close(float(best_saved["val_accuracy"]), EXPECTED["best_val_acc"])
        and close(float(winner["temperature"]), EXPECTED["temperature"])
        and close(float(winner["alpha"]), EXPECTED["alpha"])
    )
    add_check(
        "selected KD setting",
        ok,
        f"T={best_saved['temperature']}, alpha={best_saved['alpha']}, val {pct(float(best_saved['val_accuracy']))}",
    )


def show_efficiency():
    """Print size and CPU speed. DistilBERT has no accuracy in this project."""
    section("7. Size and speed")
    path = RESULTS / "efficiency.csv"
    if not path.is_file():
        add_check("efficiency", False, "efficiency.csv is missing")
        return
    rows = read_csv(path)
    print("CPU timing on an Apple M1, 4 threads, max length 128.")
    print("DistilBERT is only a size/speed reference. It was not fine-tuned here.")
    print()
    print_rows(
        rows,
        [
            ("role", "role", text),
            ("params", "total_params", lambda v: f"{int(float(v)) / 1e6:.1f}M"),
            ("disk MB", "disk_size_mb", lambda v: f"{float(v):.1f}"),
            ("1-example ms", "latency_bs1_median_ms", lambda v: f"{float(v):.2f}"),
            ("test acc", "test_accuracy", lambda v: "" if str(v).strip() == "" else pct(float(v))),
            ("kept vs teacher", "accuracy_retention", lambda v: "" if str(v).strip() == "" else pct(float(v))),
        ],
    )
    by_role = {row["role"]: row for row in rows}
    teacher = by_role.get("teacher")
    hard = by_role.get("hard_student")
    ok = (
        teacher is not None
        and hard is not None
        and int(float(teacher["total_params"])) == 109483778
        and int(float(hard["total_params"])) == 11171074
        and close(float(teacher["test_accuracy"]), EXPECTED["teacher_test_acc"])
    )
    add_check(
        "efficiency table",
        ok,
        "teacher and student sizes match the report" if ok else "unexpected parameter counts or teacher accuracy",
    )


def show_scarcity():
    """Print what happens when the student sees less labeled data."""
    section("8. Fewer labels")
    path = RESULTS / "scarcity_comparison.csv"
    if not path.is_file():
        add_check("scarcity", False, "scarcity_comparison.csv is missing")
        return
    rows = read_csv(path)
    print("Same KD setting (T=2, alpha=0.5). Three seeds at each label fraction.")
    print("The seed-by-seed file scarcity_all_runs.csv was not saved.")
    print("Rows named kd_minus_hard are the gap, in percentage points, not an accuracy.")
    print()
    shown = []
    for row in rows:
        copied = dict(row)
        value = float(row["test_accuracy_mean"])
        if row["mode"] == "kd_minus_hard":
            copied["test_shown"] = f"{100.0 * value:+.2f} points"
        else:
            copied["test_shown"] = pct(value)
        shown.append(copied)
    print_rows(
        shown,
        [
            ("fraction", "label_fraction", text),
            ("mode", "mode", text),
            ("train rows", "n_train_used", text),
            ("test", "test_shown", text),
        ],
    )
    full = [
        row
        for row in rows
        if row["label_fraction"] == "1.0" and row["mode"] in {"hard", "kd"}
    ]
    ok = len(full) == 2 and all(
        close(
            float(row["test_accuracy_mean"]),
            EXPECTED["hard_test_mean"] if row["mode"] == "hard" else EXPECTED["kd_test_mean"],
            1e-3,
        )
        for row in full
    )
    add_check(
        "scarcity full-data row",
        ok,
        "100% rows match the 3-seed test means" if ok else "100% rows do not match the summary",
    )


def verify_saved_predictions():
    """Recompute accuracy from saved arrays. This still does not train."""
    section("9. Recompute accuracy from saved arrays")
    try:
        import numpy as np
    except ImportError:
        print("Numpy is not installed, so array shapes were not checked.")
        print("The tables above still come from the CSV files.")
        add_check("array recompute", True, "skipped because numpy is not installed")
        return

    expected_shapes = {
        "teacher_train.npy": (EXPECTED["train_n"], 2),
        "teacher_val.npy": (EXPECTED["val_n"], 2),
        "teacher_test.npy": (EXPECTED["test_n"], 2),
        "teacher_train_labels.npy": (EXPECTED["train_n"],),
        "teacher_val_labels.npy": (EXPECTED["val_n"],),
        "teacher_test_labels.npy": (EXPECTED["test_n"],),
    }
    shape_ok = True
    for name, shape in expected_shapes.items():
        array = np.load(LOGITS / name)
        print(f"  {name}: shape {tuple(array.shape)}")
        if tuple(array.shape) != shape:
            shape_ok = False
    add_check("teacher logit shapes", shape_ok, "train 62349, val 5000, test 872, 2 classes")

    logits = np.load(LOGITS / "teacher_test.npy")
    labels = np.load(LOGITS / "teacher_test_labels.npy")
    pred = logits.argmax(axis=1)
    acc = float((pred == labels).mean())
    add_check(
        "teacher test recomputed",
        close(acc, EXPECTED["teacher_test_acc"], 1e-6),
        f"argmax of saved logits gives {pct(acc)}",
    )

    # Saved student predictions should match the accuracy written in each CSV.
    jobs = [
        ("hard", RESULTS / "student_hard_metrics.csv", "student_hard_seed{seed}_test"),
        ("KD", RESULTS / "student_kd_T2p0_a0p5_metrics.csv", "student_kd_T2p0_a0p5_seed{seed}_test"),
    ]
    for mode, csv_path, pattern in jobs:
        for row in unique_seed_rows(read_csv(csv_path)):
            seed = row["seed"]
            pred_path = RESULTS / (pattern.format(seed=seed) + "_preds.npy")
            label_path = RESULTS / (pattern.format(seed=seed) + "_labels.npy")
            saved_pred = np.load(pred_path)
            saved_labels = np.load(label_path)
            recomputed = float((saved_pred == saved_labels).mean())
            claimed = float(row["test_accuracy"])
            add_check(
                f"{mode} seed {seed} predictions",
                saved_pred.shape == (EXPECTED["test_n"],)
                and close(recomputed, claimed, 1e-6),
                f"file says {pct(claimed)}, predictions give {pct(recomputed)}",
            )


def show_conclusion():
    """One short reading of the result, then the pass/fail list."""
    section("10. What this means")
    print("The small student keeps about 92% of the teacher's test accuracy.")
    print("It has about 9.8 times fewer parameters and is about 16 times")
    print("faster on one sentence (CPU). Distillation was implemented and")
    print("tested. On the full dataset the gain over hard labels is about")
    print("0.11 points, and the McNemar p-value is 0.87, so it is not a")
    print("significant win. With only 1% of the labels, distillation is a")
    print("bit more helpful (about +1.0 point on the test set).")
    print()
    failed = [item for item in CHECKS if not item[1]]
    print(f"Checks: {len(CHECKS) - len(failed)} passed, {len(failed)} failed.")
    if failed:
        print("This copy does not match the report. Failed checks:")
        for name, _, detail in failed:
            print(f"  - {name}: {detail}")
        return 1
    print("PASS. Saved data, accuracy, and checks match the report.")
    print("Nothing was trained or overwritten.")
    return 0


def main():
    """Print every section, then exit 0 only when every check passed."""
    print("Knowledge Distillation project check")
    print("This demo only reads saved files. It does not train.")
    print(f"Submission folder: {ROOT}")
    show_data()
    show_files()
    show_teacher()
    show_students()
    show_mcnemar()
    show_sweep()
    show_efficiency()
    show_scarcity()
    verify_saved_predictions()
    return show_conclusion()


if __name__ == "__main__":
    sys.exit(main())
