# Experiment details (authoritative saved outputs)

Do not treat earlier progress slides or the midway progress report as the final numbers. Those documents were written before KD, the sweep, the benchmark, and the scarcity study were finished.

## Data (both local and Colab copies of `data_report.csv` match)

| Split | N | Label 0 | Label 1 |
|-------|---|---------|---------|
| train | 62349 | 27514 | 34835 |
| validation | 5000 | 2266 | 2734 |
| test | 872 | 428 | 444 |

Teacher logits shapes: train `(62349, 2)`, validation `(5000, 2)`, test `(872, 2)`.

## Teacher

- Model: `bert-base-uncased`, 3 epochs, lr 2e-5, batch 32, final epoch, Colab T4, FP16.
- Test accuracy 0.932339, macro-F1 0.932319 (`teacher_metrics.csv`).

## Students

- Same architecture for hard labels and KD.
- Hard-label test accuracy by seed: 0.850917, 0.865826, 0.856651.
- Mean ± std (unique seeds): **0.857798 ± 0.007520**.
- The hard-label CSV contains each seed twice. The duplicates match. The summary file drops them.

## KD selection

- 18 validation runs (seed 0), including extra temperatures 12 and 16 beyond the original 12-run plan.
- Best validation accuracy: **T = 2.0, alpha = 0.5, val accuracy 0.9458**.
- That setting’s 3-seed test mean: **0.858945 ± 0.004999**.
- Some other sweep cells have higher *test* accuracy. They were not chosen. Selection used validation only (`kd_best_config.json`).

## Significance

Pooled exact McNemar p = 0.869 (not significant at 0.05). Per-seed p-values: 0.568, 1.0, 1.0.

## Efficiency (Apple M1, 4 threads, max length 128, 20 warm-up, 200 timed runs)

| Model | Params | Disk MB | Median latency bs=1 (ms) |
|-------|--------|---------|--------------------------|
| Teacher | 109,483,778 | 437.96 | 46.97 |
| Hard student (seed 0 weights) | 11,171,074 | 44.69 | 2.99 |
| KD student T=2 α=0.5 (seed 0 weights) | 11,171,074 | 44.69 | 3.00 |

DistilBERT row is speed/size only. Its SST-2 accuracy was not measured.

## Scarcity (test accuracy means)

| Fraction | Hard | KD | KD − hard |
|----------|------|----|-----------|
| 1% | 0.7194 | 0.7297 | +0.0103 |
| 10% | 0.8150 | 0.8184 | +0.0034 |
| 100% | 0.8578 | 0.8589 | +0.0011 |

Seed-level file `scarcity_all_runs.csv` is missing, so scarcity confidence intervals are not in the submission.

## Contradictions checked

- Local `outputs/results/teacher_metrics.csv` matches `outputs colab/results/teacher_metrics.csv`.
- Local KD-vs-hard summary matches the Colab copy.
- Report numbers use the local `outputs/results` files after duplicate hard-label rows are removed, which is what `master_table.csv` and `kd_vs_hard_seed_summary.csv` already do.
