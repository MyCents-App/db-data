# Data Prep Report (Phase 1)
Loaded from: synthesizedData.jsonl + realData.jsonl
Valid synthetic rows: 3200
Rejected synthetic rows: 0
Valid real rows: 167
Rejected real rows: 0

All rows passed schema + reconciliation-invariant validation.

## Split (seed=42, val_frac=0.05, test_frac=0.05)
Stratified on (has_basket_discount, has_vat_line).

The real receipts in `realData.jsonl` are the deployment distribution and get
larger held-out fractions than the synthetic set (167 rows total -- a 5% test split
would be 8 rows). `real_train` is repeated **x6** in the SFT mix so the
synthetic rows do not drown it. `real_val` drives checkpoint selection; `real_test`
is scored once, at the end.

| split | n | has_discount | has_vat | both | neither | input_chars_mean | target_chars_mean |
|---|---|---|---|---|---|---|---|
| train (synthetic) | 2880 | 411 | 202 | 36 | 2231 | 593 | 344 |
| val (synthetic) | 160 | 23 | 11 | 2 | 124 | 598 | 346 |
| test (synthetic) | 160 | 23 | 11 | 2 | 124 | 610 | 361 |
| real_train | 99 | 0 | 8 | 0 | 91 | 620 | 241 |
| real_val | 34 | 0 | 3 | 0 | 31 | 731 | 278 |
| real_test | 34 | 0 | 3 | 0 | 31 | 581 | 216 |
| SFT mix | 3474 | 411 | 250 | 36 | 2777 | 597 | 327 |
