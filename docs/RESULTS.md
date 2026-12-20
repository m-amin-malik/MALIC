# MALIC — Experimental Results

## Scope and interpretation

These results are recovered from historical research artifacts. No classifier training or new inference was performed during repository preparation. The original published DeepMetaIoT paper is the primary benchmark; our MiniLM reproduction is the secondary benchmark.

## 1. Original published benchmark

| Dataset | Published accuracy (%) | Published macro-F1 (%) | Published weighted-F1 (%) |
| --- | --- | --- | --- |
| TS-N | 81.05 | 86.90 | Not established |
| TS-M | 92.31 | 94.61 | Not established |
| SensEUR | 95.72 | 96.39 | Not established |

The primary literature benchmark is Table II of the original DeepMetaIoT paper ([DOI: 10.1109/JIOT.2025.3595556](https://doi.org/10.1109/JIOT.2025.3595556)). Section IV-B of the peer-reviewed accepted manuscript identifies macro-F1 as the reported F1 metric. The upstream scripts also define macro-F1 and weighted-F1 separately. Published weighted-F1 values are not reported in Table II. Exact metric implementation equivalence, test-sample identity, and evaluation protocol equivalence have not been established. Published-reference differences are therefore descriptive rather than controlled paired statistical comparisons.

## 2. Improvement 1 — MPNet metadata embeddings

| Dataset | Model | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
| --- | --- | --- | --- | --- |
| TS-N | MiniLM baseline | 80.13 | 78.30 | 79.30 |
| TS-N | MPNet | 82.68 | 77.17 | 82.02 |
| TS-M | MiniLM baseline | 88.85 | 89.27 | 88.27 |
| TS-M | MPNet initial LR | 81.04 | 83.19 | 80.71 |
| TS-M | MPNet adjusted LR | 91.84 | 87.11 | 91.38 |
| SensEUR | MiniLM baseline | 90.52 | 93.06 | 90.47 |
| SensEUR | MPNet | 90.28 | 92.66 | 90.17 |

The baseline uses independent top-five epoch selection for each metric. MPNet uses the five epochs selected by accuracy, with all metrics summarized over those epochs. Historical test-named arrays were used for validation and epoch selection. These are not independent held-out test estimates. Epoch variability is not independent training-seed variability.

MPNet improved observed accuracy on TS-N and adjusted-LR TS-M relative to the reproduced baseline, but macro-F1 did not improve in those comparisons. SensEUR did not show an improvement in these standalone summary metrics. The TS-M learning-rate adjustment is a confounding factor.

## 3. Improvement 2 — Least Confidence active learning

### TS-M validation results

| Strategy | Budget (%) | Labeled samples | Validation accuracy (%) | Validation macro-F1 (%) | Validation weighted-F1 (%) |
| --- | --- | --- | --- | --- | --- |
| random | 20 | 238 | 77.44 | 79.42 | 76.91 |
| lc | 20 | 238 | 77.44 | 79.42 | 76.91 |
| random | 40 | 475 | 80.13 | 85.25 | 79.78 |
| lc | 40 | 475 | 87.21 | 84.70 | 85.59 |
| random | 60 | 712 | 82.15 | 86.10 | 81.94 |
| lc | 60 | 712 | 90.91 | 83.81 | 90.46 |
| random | 80 | 950 | 82.49 | 89.08 | 81.51 |
| lc | 80 | 950 | 90.91 | 87.97 | 90.29 |
| random | 100 | 1187 | 78.79 | 83.31 | 77.49 |
| lc | 100 | 1187 | 86.53 | 80.49 | 85.62 |

TS-M uses a 1,187-sample acquisition pool and 297 validation samples. The historical comparison summary explicitly states that the test dataset was not used. At 60% budget, Least Confidence improves accuracy by 8.75 percentage points and weighted-F1 by 8.52 points, while macro-F1 decreases by 2.29 points relative to random sampling. These are validation comparisons.

### SensEUR validation results

| Strategy | Budget (%) | Labeled samples | Validation accuracy (%) | Validation macro-F1 (%) | Validation weighted-F1 (%) |
| --- | --- | --- | --- | --- | --- |
| shared_initial | 20 | 122 | 82.35 | 84.79 | 80.94 |
| random | 40 | 244 | 89.54 | 92.77 | 89.53 |
| least_confidence | 40 | 244 | 91.50 | 94.21 | 91.19 |
| random | 60 | 366 | 90.85 | 94.02 | 90.87 |
| least_confidence | 60 | 366 | 93.46 | 95.54 | 93.37 |
| random | 80 | 488 | 90.20 | 92.33 | 90.24 |
| least_confidence | 80 | 488 | 92.16 | 94.82 | 92.18 |
| full_data | 100 | 610 | 93.46 | 95.59 | 93.46 |

### SensEUR held-out test results

| Strategy | Budget (%) | Labeled samples | Test accuracy (%) | Test macro-F1 (%) | Test weighted-F1 (%) |
| --- | --- | --- | --- | --- | --- |
| shared_initial | 20 | 122 | 79.82 | 83.17 | 79.01 |
| random | 40 | 244 | 85.02 | 88.97 | 85.07 |
| least_confidence | 40 | 244 | 84.40 | 87.90 | 84.57 |
| random | 60 | 366 | 84.40 | 88.61 | 84.51 |
| least_confidence | 60 | 366 | 84.71 | 88.52 | 84.65 |
| random | 80 | 488 | 82.87 | 87.00 | 83.11 |
| least_confidence | 80 | 488 | 86.24 | 89.15 | 86.25 |
| full_data | 100 | 610 | 87.77 | 90.63 | 87.72 |

The 20% initial model and 100% full-data model are shared references. SensEUR uses 610 acquisition-pool samples, 153 validation samples and 327 held-out test samples. At 80% budget, Least Confidence improves held-out accuracy by 3.36 percentage points relative to random sampling, but the paired accuracy difference is not significant after Holm correction.

## 4. Combined MPNet and Least Confidence

**Operating-point interpretation.** The TS-N 60% budget is a retrospective descriptive operating point identified from the evaluated held-out test results. The SensEUR 80% budget is identified as validation-selected in the historical completion records, with best epoch 110; the original selection chronology has not been independently reconstructed. Label savings refer to the acquisition pool and exclude validation labels.

**Statistical interpretation.** None of the 18 TS-N or 9 SensEUR paired accuracy comparisons was significant after Holm correction. Statistical superiority, equivalence, and non-inferiority were not established. SensEUR historical prediction correspondence is supported by reviewed evaluation source code and saved artifact provenance rather than independent sample identifiers. Independent bootstrap diagnostics were broadly consistent with the historical intervals, but exact historical resampling reproduction was not established.

### TS-N held-out test results

| Budget (%) | Test accuracy (%) | Test macro-F1 (%) | Test weighted-F1 (%) |
| --- | --- | --- | --- |
| 20 | 63.07 | 42.56 | 59.54 |
| 40 | 75.82 | 68.43 | 73.84 |
| 60 | 77.45 | 71.44 | 76.23 |
| 80 | 77.45 | 75.16 | 76.96 |
| 100 | 77.78 | 74.87 | 77.09 |

At 60% budget, the combined TS-N model retains 99.58% of its own full-budget observed accuracy while saving 227 acquisition-pool labels. This is a retrospective descriptive observation, not established statistical equivalence or noninferiority. Full-budget accuracy remains 3.27 percentage points below the recorded published accuracy reference.

### SensEUR matched-budget comparison

| Budget (%) | Training Samples | MiniLM Accuracy (%) | MPNet Accuracy (%) | Accuracy Improvement (pp) | MiniLM Macro-F1 (%) | MPNet Macro-F1 (%) | Macro-F1 Improvement (pp) | MiniLM Weighted-F1 (%) | MPNet Weighted-F1 (%) | Weighted-F1 Improvement (pp) | Paper Accuracy (%) | Paper macro-F1 reference (%) | Paper Accuracy Gap (pp) | Paper macro-F1 gap (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 122 | 79.82 | 80.73 | 0.92 | 83.17 | 83.95 | 0.78 | 79.01 | 80.75 | 1.75 | 95.72 | 96.39 | -14.99 | -12.44 |
| 40 | 244 | 84.40 | 85.02 | 0.61 | 87.90 | 88.11 | 0.21 | 84.57 | 84.92 | 0.35 | 95.72 | 96.39 | -10.70 | -8.28 |
| 60 | 366 | 84.71 | 87.16 | 2.45 | 88.52 | 90.21 | 1.69 | 84.65 | 87.05 | 2.39 | 95.72 | 96.39 | -8.56 | -6.18 |
| 80 | 488 | 86.24 | 87.77 | 1.53 | 89.15 | 90.66 | 1.51 | 86.25 | 87.79 | 1.54 | 95.72 | 96.39 | -7.95 | -5.73 |
| 100 | 610 | 87.77 | 88.07 | 0.31 | 90.63 | 90.99 | 0.36 | 87.72 | 88.02 | 0.30 | 95.72 | 96.39 | -7.65 | -5.40 |

The combined SensEUR model at 80% budget matches the observed accuracy of the historical MiniLM full-budget reference, using 122 fewer acquisition-pool labels. This does not establish statistical equivalence.

## 5. Statistical interpretation

TS-N: 18 paired accuracy comparisons, with zero significant comparisons after Holm correction. The historical analysis is exploratory and uses a single training seed. Its paired bootstrap does not capture training-seed variability.

SensEUR: nine paired accuracy comparisons, with zero significant comparisons after Holm correction. The final table records a reviewed source/provenance field alongside an older pending sample-order field. The dedicated historical order review and completion manifest are preserved in the internal evidence report. Sample alignment was not independently replayed during portable repository preparation.

Neither statistical superiority nor statistical equivalence should be inferred from a non-significant difference. No MPNet random-sampling control is available for isolating the effects of metadata representation and acquisition strategy in the combined experiments.

## 6. Reproducibility and release limitations

- Seven selected historical checkpoints passed exact weight-tensor equivalence checks against the portable architecture adapter.
- This does not establish optimizer-state equivalence, prediction equivalence or full training reproducibility.
- Historical dataset split identities were verified, but complete feature, metadata and label alignment was not independently replayed.
- Combined experiments are available for TS-N and SensEUR, not TS-M.
- Raw datasets, historical checkpoints and internal research evidence are not included in the portable repository.
- Public redistribution permission for upstream code remains unresolved.

## 7. Conclusion

The historical experiments provide evidence of labeling efficiency and improvements in selected metrics relative to our reproduced reference models. They do not establish universal improvement over the original published DeepMetaIoT results or statistically significant superiority across the evaluated settings.


## TS-N MiniLM active learning

This section documents Improvement 2 independently of the
combined MPNet and Least Confidence improvement.

Random Sampling is the controlled acquisition baseline.
Least Confidence (LC) is the proposed acquisition strategy.
Both strategies share the initial 20% MiniLM model.

### Original published benchmark

The original published DeepMetaIoT paper is the primary
benchmark. The controlled MiniLM baseline is secondary.

| Benchmark | Accuracy (%) | Macro-F1 (%) | Weighted-F1 (%) |
| --- | --- | --- | --- |
| Original published DeepMetaIoT | 81.05 | 86.90 | Not reported |
| Controlled MiniLM fair baseline | 76.80 | 72.78 | 76.12 |

The accepted manuscript identifies the published F1 metric as macro-F1, but exact implementation and evaluation protocol equivalence remain unverified.
No direct macro-F1 or weighted-F1 superiority claim is made
against that published F1 reference. Published reference
values are preserved from historical research records and
have not been independently reverified in this release audit.

### Validation results

All metrics are percentages.

| Budget (%) | Labels | Random accuracy | LC accuracy | Random macro-F1 | LC macro-F1 |
| --- | --- | --- | --- | --- | --- |
| 20 | 114 | 64.34 | 64.34 | 33.46 | 33.46 |
| 40 | 228 | 74.83 | 74.83 | 59.45 | 58.61 |
| 60 | 342 | 76.92 | 77.62 | 66.19 | 61.57 |
| 80 | 456 | 78.32 | 81.12 | 67.86 | 70.68 |
| 100 | 569 | 81.12 | 81.12 | 75.70 | 67.94 |

The validation source does not provide complete weighted-F1
values for both strategies. Missing values are not invented.

### Controlled shared held-out test results

All metrics are percentages. The historical held-out test
contains 306 observations.

| Budget (%) | Labels | Random accuracy | Random macro-F1 | Random weighted-F1 | LC accuracy | LC macro-F1 | LC weighted-F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 20 | 114 | 65.03 | 45.93 | 62.65 | 65.03 | 45.93 | 62.65 |
| 40 | 228 | 74.18 | 66.30 | 72.95 | 73.86 | 67.05 | 73.81 |
| 60 | 342 | 73.86 | 71.67 | 73.04 | 77.45 | 74.56 | 77.02 |
| 80 | 456 | 76.47 | 75.59 | 75.68 | 76.80 | 79.79 | 75.94 |
| 100 | 569 | 77.12 | 78.39 | 76.33 | 78.10 | 75.81 | 76.84 |

### Matched-budget differences

Differences are percentage points. Positive values favor LC,
except the final column, which compares LC accuracy against
the published accuracy reference.

| Budget (%) | Accuracy difference | Macro-F1 difference | Weighted-F1 difference | LC accuracy gap vs paper |
| --- | --- | --- | --- | --- |
| 20 | +0.00 | +0.00 | +0.00 | -16.02 |
| 40 | -0.33 | +0.75 | +0.86 | -7.19 |
| 60 | +3.59 | +2.89 | +3.98 | -3.60 |
| 80 | +0.33 | +4.20 | +0.26 | -4.25 |
| 100 | +0.98 | -2.57 | +0.52 | -2.95 |

### Interpretation

- At the 80% budget, LC achieved the same recorded held-out
  accuracy as the controlled full-budget MiniLM baseline.
- This used 113 fewer training labels, equivalent
  to 19.86% of the 569-sample acquisition pool.
- Macro-F1 at that budget was +7.01 percentage
  points above the controlled full-budget baseline.
- The highest LC held-out accuracy was
  78.10%, with a descriptive accuracy gap of
  -2.95 percentage points against the
  published reference.
- LC does not consistently improve every metric at every
  budget. These descriptive differences do not establish
  statistical superiority or equivalence.
- Label budgets are acquisition-pool percentages, not
  percentages of the complete dataset.
- The 100% strategies contain the full acquisition pool;
  different historical training paths may yield different
  model results.

### Historical numerical provenance

The tables were generated from these preserved historical
result files:

- ts_n_active_learning_complete.csv
- ts_n_final_matched_budget_comparison.csv
- ts_n_final_paper_benchmark.csv

The source files and their SHA256 hashes are recorded in the
internal release-candidate evidence manifest. No new model
training or inference was performed to produce these tables.

