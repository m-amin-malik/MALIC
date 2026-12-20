# MALIC

A research implementation extending DeepMetaIoT for multimodal
classification of Internet of Things (IoT) sensor time-series data.

## Research Objectives

### Improvement 1: Enhanced Metadata Representation

Replace the baseline 384-dimensional MiniLM metadata embeddings
with 768-dimensional MPNet embeddings.

- Baseline: sentence-transformers/all-MiniLM-L6-v2
- Proposed: sentence-transformers/all-mpnet-base-v2

The objective is to investigate whether richer semantic metadata
representations improve sensor classification.

### Improvement 2: Uncertainty-Based Active Learning

Introduce Least Confidence acquisition to prioritize informative
unlabeled samples.

Random sampling is retained as the comparison strategy.

The labeling budgets are 20%, 40%, 60%, 80%, and 100%
of the acquisition pool.

### Combined Evaluation: MALIC

Combine MPNet metadata embeddings with Least Confidence
active learning for TS-N and SensEUR.

## Datasets

| Dataset | Samples | Time steps | Classes |
|---|---:|---:|---:|
| TS-N | 1018 | 168 | 19 |
| TS-M | 2121 | 96 | 21 |
| SensEUR | 1090 | 194 | 12 |

Historical dataset partitions are reused rather than regenerated.

## Repository Structure

    MALIC/
    |-- improvement_2/active_learning/
    |-- configs/
    |-- docs/
    |-- evaluation/
    |-- improvement_1/
    |   `-- embedding_generation/
    |-- models/
    |-- preprocessing/
    |-- tests/
    |-- training/
    |-- run.py
    |-- requirements.txt
    |-- requirements-embeddings.txt
    `-- README.md

## Installation

The recorded research environment uses Python 3.13.16.

Create an isolated environment:

    python -m venv .venv

Linux or macOS:

    source .venv/bin/activate

Windows PowerShell:

    .venv\Scripts\Activate.ps1

Install core dependencies:

    python -m pip install -r requirements.txt

For metadata embedding generation, install a platform-compatible
PyTorch distribution and then:

    python -m pip install -r requirements-embeddings.txt

Clean-environment installation has not yet been verified.

See [Environment](docs/ENVIRONMENT.md).

## External DeepMetaIoT Dependency

The original architecture is obtained from an external checkout:

    git clone https://github.com/skinan/DeepMetaIoT.git upstream/DeepMetaIoT
    git -C upstream/DeepMetaIoT checkout da126d9163e029ed839f43beef3653e65ecce850

The original repository is not bundled with this implementation.

Upstream redistribution permission must not be assumed.

## Command-Line Interface

Inspect available commands:

    python run.py --help

| Command | Purpose |
|---|---|
| config | Inspect experiment configurations |
| protocol | Inspect active learning protocols |
| train | Execute standalone training |
| acquire | Execute an acquisition round |
| active-train | Train an active learning budget |
| summarize | Summarize historical metric histories |
| evaluate | Evaluate saved classification probabilities |

Each command provides its own help:

    python run.py config --help
    python run.py protocol --help
    python run.py train --help
    python run.py acquire --help
    python run.py active-train --help
    python run.py summarize --help
    python run.py evaluate --help

Example protocol inspection:

    python run.py protocol --dataset TS-N --encoder mpnet --strategy least_confidence --budget 40

Training requires prepared arrays, explicit training
acknowledgement and an external output directory.

The historical standalone protocol uses the test-named
partition as validation. Its metrics are not independent
held-out test estimates.

## Active Learning

Acquisition and training require prepared arrays, aligned sample
indices, historical split identities and checkpoint provenance.

Historical acquisition indices are training-relative.
The portable workflow uses original dataset indices.

Historical acquisition replay must preserve training-relative
sampling order and tie-breaking before mapping selected indices
into original dataset coordinates.

A fully automated raw-data-to-results pipeline is not provided.

Automatic active learning resume is disabled.

## Checkpoint Management

The training/checkpoint_management.py module provides
deterministic best-checkpoint selection, SHA256 verification,
source manifest verification and resume artifact inspection.

These utilities are callable through Python and are not
automatically invoked by the current training CLI.

## Tests

Run the repository test suite:

    python -m unittest discover -s tests -v

The repository preparation phase verified 75 passing tests.

These tests cover preprocessing, acquisition, evaluation,
configuration, command-line interfaces and checkpoint provenance.

They do not establish complete end-to-end training reproducibility.

## Research Results

The original published DeepMetaIoT paper is the primary benchmark.
Our reproduced baseline is the secondary benchmark.

See [Historical Results](docs/RESULTS.md).

## Reproducibility

See [Reproducibility](docs/REPRODUCIBILITY.md) for experimental
protocols, historical limitations and checkpoint verification.

## Attribution and Release Status

See [Attribution](docs/ATTRIBUTION.md).

The author has confirmed authority to publish the MALIC implementation.
No upstream license or redistribution permission is asserted.


## Publication scope

MALIC publishes the independently developed research extensions (MPNet metadata
representation and least-confidence active learning), with any third-party
material subject to applicable permissions. The original DeepMetaIoT architecture
is used through an externally obtained, pinned checkout; its source code,
datasets, checkpoints and generated embeddings are not bundled.

The author has confirmed authority to publish this implementation. No upstream
redistribution permission or general open-source license is asserted. See
[Attribution and licensing](docs/ATTRIBUTION.md) for details.
