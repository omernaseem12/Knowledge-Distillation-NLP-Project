# Project structure (submission copy)

```
FINAL_SUBMISSION/
├── RUN_INSTRUCTIONS.md
├── 01_REPORT/FINAL_PROJECT_REPORT.pdf
├── 02_SOURCE_CODE/
│   ├── src/                  training, KD, benchmark, plots
│   ├── configs/              teacher.yaml, student.yaml
│   ├── tests/                unit tests (39 passed at packaging time)
│   └── requirements.txt
├── 03_DATA/
│   ├── data_report.csv
│   └── splits/               fixed train/val indices, seed 42
├── 04_MODEL_CHECKPOINTS/
│   ├── teacher/
│   └── student/hard/ and student/kd_T2p0_a0p5/
├── 05_EXPERIMENTAL_RESULTS/
│   ├── results/              CSVs and JSON used by the report
│   ├── figures/
│   └── logits/               teacher_{train,val,test}.npy + labels
├── 06_DEMO/
│   └── check_project.py      prints saved results and checks them (no training)
└── 07_DOCUMENTATION/
```

## Main scripts

| File | Role |
|------|------|
| `src/data.py` | Load SST-2, fixed split, tokenize, data report |
| `src/train_teacher.py` | Fine-tune BERT-base and save logits |
| `src/losses.py` | Distillation loss |
| `src/models.py` | Load the 4-layer student |
| `src/train_student.py` | Hard-label or KD training (`--kd --T --alpha --seed`) |
| `src/sweep_kd.py` | Validation sweep over T and alpha |
| `src/benchmark.py` | Parameter count, disk size, CPU latency |
| `src/run_scarcity.py` | 1% / 10% / 100% label comparison |
| `src/build_master_table.py` | Merge saved metrics |
| `src/plots.py` | Figures from saved tables |
| `src/metrics.py` | Shared metric helpers |
| `06_DEMO/check_project.py` | Print and check saved results. Does not train. |

Empty optional pieces were filled in later milestones. `src/__init__.py` is still empty on purpose.
