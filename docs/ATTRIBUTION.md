# Attribution and Licensing Status

## Original research

Muhammad Sakib Khan Inan, Kewen Liao, Haifeng Shen, Prem Prakash Jayaraman,
Federico Montori, and Dimitrios Georgakopoulos.
*DeepMetaIoT: A Multimodal Deep Learning Framework Harnessing Metadata for
IoT Sensor Data Classification*. IEEE Internet of Things Journal, 2025,
12(20), 42352–42363. DOI: https://doi.org/10.1109/JIOT.2025.3595556.

Original implementation: https://github.com/skinan/DeepMetaIoT

Recorded upstream commit:
`da126d9163e029ed839f43beef3653e65ecce850`

Please cite the original paper when using its research resources.

## MALIC research extensions

1. Enhanced semantic metadata representation using MPNet embeddings.
2. Uncertainty-based active learning using least-confidence acquisition.

MALIC combines these two enhancements. Their integrated evaluation is not
a third independent methodological contribution. Credit for the underlying
DeepMetaIoT architecture remains with its original authors.

## External resources

This repository does not bundle the original DeepMetaIoT checkout, datasets,
historical checkpoints, generated embeddings or original paper.

The architecture adapter requires a separately obtained, trusted upstream
checkout at the recorded commit. It verifies the required source files,
loads the relevant architecture definitions at runtime, and applies the
recorded in-memory GRU compatibility adjustment. Users are responsible for
following applicable upstream terms and obtaining any permissions required
for their own use of third-party code and data.

Metadata encoder checkpoints and Python dependencies are obtained separately
and remain subject to their respective terms.

## Publication and licensing scope

The MALIC author has confirmed that the released implementation consists
of independently developed or appropriately permitted material, and that
applicable ownership and publication approvals have been addressed.

No upstream license file was located in the recorded checkout during the
audit. This repository does not claim permission to redistribute upstream
source code or third-party resources. The author confirmation is not an
independent legal clearance or a license grant from the upstream authors.

No general open-source redistribution license is assigned to MALIC by this
document. Third-party rights and terms remain unaffected.
