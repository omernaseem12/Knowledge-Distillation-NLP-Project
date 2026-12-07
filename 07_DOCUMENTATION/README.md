# Knowledge Distillation for Efficient Text Classification

**Group:** Omer Naseem Chaudhry, Abdul Moiz Hassan, Ali Sajid

## What this project is

A research comparison, not a product. We fine-tune a large BERT teacher on SST-2 sentiment classification, then train a much smaller student either on true labels only or with the teacher’s soft logits (knowledge distillation). We measure accuracy and CPU efficiency.

## Research question

Does logit distillation beat hard-label training for the same small student, and how much size and speed does the student save versus the teacher?

## Dataset

- SST-2 (GLUE), loaded in code as `nyu-mll/glue`, config `sst2`.
- Train 62,349 / validation 5,000 / test 872 (seed 42).
- Test set = official GLUE validation split (GLUE test labels are hidden).
- Labels: 0 = negative, 1 = positive.
- Tokenizer: `bert-base-uncased`, max length 128, dynamic padding.
- Download happens automatically through Hugging Face `datasets` when `src/data.py` is run. The raw corpus is not copied into this folder.

## Models

| Role | Name | Notes |
|------|------|--------|
| Teacher | `bert-base-uncased` | 3 epochs, lr 2e-5, final epoch kept |
| Student | `google/bert_uncased_L-4_H-256_A-4` | 5 epochs, lr 1e-4, best validation accuracy kept |
| KD setting used for the final comparison | T = 2, alpha = 0.5 | Chosen by validation accuracy on an 18-run sweep |

## Experiments that were actually run

1. Teacher fine-tune and saved logits.
2. Hard-label student, seeds 0, 1, 2.
3. KD sweep (T in {1, 2, 4, 8, 12, 16}, alpha in {0.3, 0.5, 0.7}), seed 0; best setting retrained for 3 seeds.
4. McNemar test of KD vs hard labels on the test set.
5. CPU size and latency benchmark (Apple M1, 4 threads).
6. Label-scarcity comparison at 1%, 10%, and 100% (aggregate table only).

Not run: hidden-state distillation, BiLSTM student, AG News, fine-tuned DistilBERT accuracy (DistilBERT appears only as a size/speed reference).

## Results (short)

See `01_REPORT/FINAL_PROJECT_REPORT.pdf` and `05_EXPERIMENTAL_RESULTS/results/master_table.csv`.

- Teacher test accuracy: **93.23%**
- Hard-label student test accuracy: **85.78% ± 0.75** (3 seeds)
- KD student (T=2, α=0.5) test accuracy: **85.89% ± 0.50** (3 seeds)
- McNemar pooled p-value: **0.87** (not a significant KD gain)
- Student vs teacher: about **9.8× fewer parameters**, about **15.7× lower** single-example CPU latency, about **92%** accuracy retention

## Install and inspect

From the submission root, show the saved results without training:

```bash
python3 06_DEMO/check_project.py
```

The script prints the data split, accuracy, McNemar test, efficiency, and scarcity tables, then checks those numbers against the report. It does not train and it does not change any file. `PASS` means this copy matches the report.

More detail is in `RUN_INSTRUCTIONS.md`. Unit tests (`pytest` inside `02_SOURCE_CODE/`) check the code only. Full training commands will overwrite outputs if you run them again.

## Known limitations

- One teacher training run.
- Test set has only 872 examples, so small accuracy gaps are uncertain.
- Latency depends on the Apple M1 measurement protocol recorded in `efficiency_run_meta.json`.
- `scarcity_all_runs.csv` (seed-level scarcity rows) is not in the saved outputs.
- Intermediate KD sweep checkpoints are not included; their metrics are in `kd_sweep_seed0.csv`.
