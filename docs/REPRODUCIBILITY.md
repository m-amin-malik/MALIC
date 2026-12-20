# Reproducibility and Experimental Protocols

## Historical Dataset Partitions

| Partition | TS-N | TS-M | SensEUR |
|---|---:|---:|---:|
| Total samples | 1018 | 2121 | 1090 |
| Training | 712 | 1484 | 763 |
| Test-named partition | 306 | 637 | 327 |
| Acquisition pool | 569 | 1187 | 610 |
| Active learning validation | 143 | 297 | 153 |
| Initial labeled | 114 | 238 | 122 |
| Initial unlabeled | 455 | 949 | 488 |

All 18 historical split files were verified.

Forward and inverse index conversion, ordering and partition
isolation were verified for all three datasets.

Historical experiment consumption of every verified split file
and complete feature-metadata-label alignment have not been
independently established.

## Active Learning Budgets

| Budget | TS-N | TS-M | SensEUR |
|---|---:|---:|---:|
| 20% | 114 | 238 | 122 |
| 40% | 228 | 475 | 244 |
| 60% | 342 | 712 | 366 |
| 80% | 456 | 950 | 488 |
| 100% | 569 | 1187 | 610 |

The acquisition pool excludes validation and test samples.

Least Confidence ranks unlabeled samples by ascending maximum
predicted class probability.

Historical acquisition replay must preserve training-relative
sampling order and tie-breaking before converting indices into
original dataset coordinates.

## Standalone Training

Historical standalone experiments used 200 training epochs
and a recorded base seed of 100.

TS-M experiments include original and adjusted learning rates.
This adjustment is a potential confounding factor when
attributing improvements exclusively to MPNet embeddings.

The historical test-named partition was supplied to model.fit()
as validation data.

These results are not independent held-out test estimates.

## Historical Metric Aggregation

The reproduced baseline independently selected the five highest
epochs for each reported metric.

MPNet experiments selected the five highest validation-accuracy
epochs and calculated other metrics on those same epochs.

These different selection procedures limit direct comparability.

Standard deviations across selected epochs do not represent
variability across independent training seeds.

## Active Learning Initialization

The implementation includes frozen initial checkpoints,
fresh optimizers and sequential warm starts.

Some historical protocol parameters and checkpoint identities
require explicit caller-supplied evidence.

The portable configuration does not establish exact historical
initialization equivalence for every experiment.

## Architecture and Checkpoint Verification

- Six model architecture configurations.
- 108 successful runtime structural checks.
- Seven selected historical checkpoint comparisons.
- Exact equivalence of 924 model weight tensors.
- Exact equivalence of 22,452,349 parameter values.
- Maximum absolute tensor difference: 0.0.

These checks concern selected standalone checkpoints.

They do not establish active learning checkpoint equivalence,
optimizer-state equivalence or prediction equivalence.

## Best-Checkpoint Selection

The portable checkpoint management module selects the earliest
epoch attaining maximum validation accuracy.

Missing selected checkpoints are rejected rather than replaced
with another epoch.

Checkpoint and training history SHA256 identities are recorded.

The utility is available through Python but is not automatically
invoked by the current training CLI.

The utility does not retroactively modify historical selections.

## Resume and Training Continuation

Standalone training exposes a resume interface.

Active learning automatic resume is disabled.

Resume artifact inspection is implemented, but complete runtime
resume behavior, optimizer-state restoration and random-state
continuity have not been independently verified.

## Verification Scope

- Repository tests: 75 passed.
- Historical split files: 18 verified.
- Historical standalone experiments: 7 verified.
- Historical metric means: 21 verified.
- Selected historical checkpoints: 7 verified.
- Exact checkpoint tensors: 924 verified.

No additional training or inference was performed during
repository preparation.

The exact original 459-cell notebook baseline was not recovered.

The available 448 historical source occurrences and supplementary
integrity evidence were preserved and verified.

## Remaining Limitations

- Full end-to-end training reproducibility is not established.
- Clean-environment installation is not established.
- Numerical regeneration of metadata embeddings is not verified.
- Complete historical acquisition replay is not verified.
- Feature, metadata and label alignment remains caller-dependent.
- Optimizer-state equivalence is not verified.
- Active learning automatic resume is disabled.
- Upstream source redistribution permission is not asserted; the upstream checkout is obtained separately.


## Publication scope

The MALIC implementation is provided separately from the original
DeepMetaIoT checkout and research resources. Obtain external dependencies
and datasets from their respective sources under applicable terms. The
documented tests and historical numerical verification do not establish
independent end-to-end training reproducibility. See
[ATTRIBUTION.md](ATTRIBUTION.md) for publication and licensing scope.
