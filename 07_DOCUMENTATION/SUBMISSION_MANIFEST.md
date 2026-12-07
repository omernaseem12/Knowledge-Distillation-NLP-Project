# Submission manifest

**Status:** READY WITH MINOR LIMITATIONS

The core research comparison (teacher, hard-label student, logit KD, significance test, size/speed, scarcity aggregate) is present and matches the 2-page report. Full one-command reproduction of training needs a GPU and a fresh download of SST-2. Re-running training would overwrite results, so packaging did not retrain anything.

## Completion

| Component | Status |
|-----------|--------|
| Data load, split, tokenize, leakage check | Complete (code + saved indices + data report) |
| Teacher training, evaluation, logits | Complete (checkpoint + metrics + logits) |
| Hard-label student, 3 seeds | Complete |
| KD loss and KD training | Complete for logit KD |
| T / alpha selection on validation | Complete (18-run sweep; best T=2, α=0.5) |
| 3-seed KD evaluation + McNemar | Complete |
| Teacher vs student accuracy comparison | Complete |
| Model size and CPU latency | Complete (Apple M1 protocol) |
| Label scarcity aggregate | Complete as a summary table |
| Seed-level scarcity file | Missing (`scarcity_all_runs.csv`) |
| Hidden-state KD, BiLSTM, AG News | Not done (optional) |
| DistilBERT SST-2 accuracy | Not measured (speed/size reference only) |
| Results demo | `06_DEMO/check_project.py` reads saved outputs and prints them. It does not train. |

## Important files

| File | Purpose | Required | Verified |
|------|---------|----------|----------|
| `01_REPORT/FINAL_PROJECT_REPORT.pdf` | 1-page report (limit is 2) | Yes | Text and page count checked |
| `02_SOURCE_CODE/src/*.py` | Implementation | Yes | Unit tests: 39 passed before packaging |
| `02_SOURCE_CODE/configs/*.yaml` | Hyperparameters | Yes | Match saved run configs |
| `02_SOURCE_CODE/requirements.txt` | Dependencies | Yes | Present |
| `03_DATA/data_report.csv` | Split sizes and class counts | Yes | Matches 62349 / 5000 / 872 |
| `03_DATA/splits/*` | Fixed indices | Yes | Files present |
| `04_MODEL_CHECKPOINTS/teacher/` | Teacher weights | Yes | `model.safetensors` + `teacher_run_config.json` |
| `04_MODEL_CHECKPOINTS/student/hard/seed_{0,1,2}/` | Hard-label students | Yes | Weights present |
| `04_MODEL_CHECKPOINTS/student/kd_T2p0_a0p5/seed_{0,1,2}/` | Selected KD students | Yes | `run_config.json` says T=2, α=0.5 |
| `05_EXPERIMENTAL_RESULTS/logits/teacher_*.npy` | Teacher soft targets | Yes | Shapes (62349/5000/872, 2) |
| `05_EXPERIMENTAL_RESULTS/results/master_table.csv` | Combined results | Yes | Used for the report |
| `05_EXPERIMENTAL_RESULTS/results/efficiency.csv` | Size and latency | Yes | Apple M1 metadata saved |
| `05_EXPERIMENTAL_RESULTS/results/kd_sweep_seed0.csv` | All 18 sweep cells | Yes | Best val cell is T=2, α=0.5 |
| `05_EXPERIMENTAL_RESULTS/figures/` | Plots | Useful | Present; not required to read the numbers |
| `06_DEMO/check_project.py` | Print data, accuracy, and checks | Yes, for inspection | Reads saved files only; does not train |
| `RUN_INSTRUCTIONS.md` | Commands | Yes | Commands match current argparse usage in README/scripts |

## Intentionally excluded

| Item | Why |
|------|-----|
| `.venv/`, `.git/`, `__pycache__/`, `.DS_Store` | Environment, history, and junk |
| Full KD sweep checkpoints (T/α other than 2/0.5) | Large intermediate weights; metrics kept in `kd_sweep_seed0.csv` |
| `outputs colab/` duplicate tree | Same teacher metrics and KD summary as `outputs/`; copying both would duplicate ~1.4 GB |
| `outputs/logits/_smoke_synthetic/` | Synthetic smoke files, not the real teacher |
| Midway slides, midway progress report, 6-page draft report | Written before the final experiments or longer than the required report |
| `m6-code.zip` | Old code snapshot; current source is in `02_SOURCE_CODE/` |

## Known limitations

- Report claims only what the CSVs support. KD does not significantly beat hard labels on the full test set.
- Latency is for one Apple M1 measurement protocol, not a universal speed.
- Scarcity seed-level CSV is missing.
- Checkpoints were not reloaded into a full GPU evaluation during this audit (that would risk rewriting results). Logit array shapes, metric files, run configs, and unit tests were checked instead.
