# Dataset

**Name:** SST-2 (Stanford Sentiment Treebank, binary), distributed through GLUE.

**How the code loads it:** `datasets.load_dataset("nyu-mll/glue", "sst2")`, with a fallback to `load_dataset("glue", "sst2")` on older Hugging Face installs.

**Why it is not copied here:** The corpus is downloaded from Hugging Face at runtime. Redistributing another full copy is unnecessary.

**Our splits (seed 42):**

- Official train (67,349) → our train 62,349 + validation 5,000.
- Official GLUE validation (872) → our test set.
- Indices: `splits/train_indices.npy`, `splits/val_indices.npy`, `splits/split_meta.json`.
- Class counts and length stats: `data_report.csv`.

**Labels:** 0 = negative, 1 = positive.

**Tokenizer:** `bert-base-uncased`, truncation at 128 tokens, padding applied per batch (dynamic padding), not stored as padded tensors.

**Leakage:** The data script compares test sentences with train and validation. The completed run reported zero overlap.
