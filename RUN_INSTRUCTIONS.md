# How to run this submission

These commands match the current scripts in `02_SOURCE_CODE/`.  
**Do not re-run training if you only want to inspect the saved results.** Training scripts append or overwrite files under `outputs/`. The numbers in the report come from the copies in `05_EXPERIMENTAL_RESULTS/`.

## 1. Environment

```bash
cd 02_SOURCE_CODE
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.10+ is required. This package was developed on Python 3.13. Training used a Google Colab T4 GPU. Latency numbers in the report were measured on an Apple M1 CPU.

## 2. Check the saved project (do this; do not train)

From the submission root (`FINAL_SUBMISSION/`):

```bash
python3 06_DEMO/check_project.py
```

This is the demo. It prints the data split, teacher and student accuracy, the McNemar test, the T/alpha sweep, size and speed, and the label-scarcity table. It then recomputes accuracy from the saved prediction files when numpy is installed. It does not train and it does not write any result file. A matching copy ends with `PASS`.

Numpy is optional for the printed tables. It is already listed in `02_SOURCE_CODE/requirements.txt` if you also want the array check.

## 3. Check the code without training

From `02_SOURCE_CODE/`:

```bash
pytest tests/ -q
```

This checks the distillation loss, metrics helpers, and related unit tests. It does not retrain models. The accuracy numbers to trust are the ones printed by `06_DEMO/check_project.py`, which reads `05_EXPERIMENTAL_RESULTS/`.

## 4. Where the finished experiments already are

| What | Path in this folder |
|------|---------------------|
| Data report and split sizes | `03_DATA/data_report.csv` |
| Fixed split indices (seed 42) | `03_DATA/splits/` |
| Teacher weights | `04_MODEL_CHECKPOINTS/teacher/` |
| Hard-label students (seeds 0, 1, 2) | `04_MODEL_CHECKPOINTS/student/hard/` |
| Selected KD students (T=2, alpha=0.5, seeds 0, 1, 2) | `04_MODEL_CHECKPOINTS/student/kd_T2p0_a0p5/` |
| Teacher logits | `05_EXPERIMENTAL_RESULTS/logits/teacher_{train,val,test}.npy` |
| Metrics used in the report | `05_EXPERIMENTAL_RESULTS/results/` |
| Figures | `05_EXPERIMENTAL_RESULTS/figures/` |

Read these files first:

- `results/teacher_metrics.csv`
- `results/kd_vs_hard_seed_summary.csv`
- `results/kd_vs_hard_mcnemar.csv`
- `results/kd_best_config.json`
- `results/efficiency.csv`
- `results/scarcity_comparison.csv`
- `results/master_table.csv`

## 5. Commands that reproduce training (only if you intend to retrain)

Run them from `02_SOURCE_CODE/` after the data and code are on the machine. They will write a new `outputs/` folder and **can change saved metrics** if pointed at an existing results directory.

```bash
python src/data.py
python src/train_teacher.py --config configs/teacher.yaml
python src/train_student.py --config configs/student.yaml --seeds 0,1,2
python src/sweep_kd.py --config configs/student.yaml --extra_T 12,16
python src/train_student.py --config configs/student.yaml --kd --T 2 --alpha 0.5 --seed 0
python src/train_student.py --config configs/student.yaml --kd --T 2 --alpha 0.5 --seed 1
python src/train_student.py --config configs/student.yaml --kd --T 2 --alpha 0.5 --seed 2
python src/benchmark.py
python src/run_scarcity.py --config configs/student.yaml --skip_existing
python src/build_master_table.py
python src/plots.py --all
```

Teacher and student training need a GPU for a practical runtime. `benchmark.py` is a CPU measurement and should be run on the machine you want to report.

## 6. What this package does not re-run for you

The submitted metrics were **not** regenerated during packaging. They are the files produced by the original Colab training runs and the local CPU benchmark.
