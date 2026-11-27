# Processed ECG dataset

[English README](../../README.en.md) · [Türkçe veri açıklaması](README%28processed%29.md)

The signals and beat locations in this directory derive from the MIT-BIH Arrhythmia Database and MIT-BIH Noise Stress Test Database on PhysioNet. Both source databases and this derived data package are available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).

- George Moody and Roger Mark. MIT-BIH Arrhythmia Database, v1.0.0. [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) · [DOI](https://doi.org/10.13026/C2F305)
- George Moody and Roger Mark. MIT-BIH Noise Stress Test Database, v1.0.0. [PhysioNet](https://physionet.org/content/nstdb/1.0.0/) · [DOI](https://doi.org/10.13026/C2HS3T)
- Moody and Mark. Original description of the MIT-BIH Arrhythmia Database. [IEEE](https://doi.org/10.1109/51.932724)
- Moody, Muldrow and Mark. *A noise stress test for arrhythmia detectors*, 1984. [Original publication](https://ecg.mit.edu/george/publications/nst-cinc-1984.pdf)
- Pollard et al. *PhysioNet as a global platform for biomedical research*, 2026. [Nature Health](https://doi.org/10.1038/s44360-026-00096-z)

The package contains 10-second MLII windows and their paired versions with baseline wander (BW), muscle artifact (MA) and electrode motion (EM). Use the signal and reference arrays, manifest, beat annotations and verification metadata together. The generation script is [src/make_dataset.py](../../src/make_dataset.py).

This notice applies to the data package.

