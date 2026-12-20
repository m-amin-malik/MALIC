# Research Environment

## Recorded Runtime

- Python: 3.13.16
- Platform: Linux-6.6.159+-x86_64-with-glibc2.39
- Upstream commit: da126d9163e029ed839f43beef3653e65ecce850

## Recorded Package Versions

| Package | Version |
|---|---|
| tensorflow | 2.21.0 |
| keras | 3.13.2 |
| numpy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| scipy | 1.16.3 |
| sentence-transformers | 5.7.0 |
| transformers | 5.24.0 |
| torch | 2.14.1+cu130 |
| huggingface-hub | 1.33.0 |
| h5py | 3.14.0 |
| joblib | 1.6.0 |
| tqdm | 4.67.3 |

## Compatibility Considerations

- Requirements preserve observed research dependency versions.
- They are not a certified cross-platform dependency lockfile.
- Clean-environment installation has not been verified.
- Install a platform-compatible PyTorch distribution.
- The historical PyTorch build includes a CUDA-specific suffix.
- Pandas 2.2.3 produced a downcasting FutureWarning.
- Historical model restoration required GRU compatibility handling.
- Safe model deserialization was used during checkpoint verification.
- Some construction and deserialization warnings were observed.
- Exact GPU training reproducibility has not been established.
