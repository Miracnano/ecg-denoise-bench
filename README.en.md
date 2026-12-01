# ECG Denoising Benchmark

**English** · [Türkçe](README.md)

This project compares ECG denoising methods on MIT-BIH Arrhythmia Database signals with controlled noise from the MIT-BIH Noise Stress Test Database (NSTDB). It compares the NeuroKit2 reference, three classical filters and a small 1D convolutional denoising autoencoder (ConvDAE). Mean SNR improvement is the primary waveform metric. The project also measures RMSE, PRD, Pearson correlation and R-peak detection against the MIT-BIH annotations.

[Project plan](PROJE.en.md) · [Processed dataset and attribution](data/processed/README%28processed%29.en.md) · [Week 3 report (PDF)](results/reports/hafta3_yorum_raporu.en.pdf) · [Week 3 report (Word)](results/reports/hafta3_yorum_raporu.en.docx)

## Setup

The reference environment is **Windows x64 with Python 3.13.9 on CPU**. Use Python 3.13 to match it. `requirements.txt` pins the packages used directly by the project. The CPU PyTorch wheel comes from the [official PyTorch index](https://download.pytorch.org/whl/cpu/torch/).

Run these commands in the repository root from PowerShell:

~~~powershell
python --version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

An equivalent Conda setup is `conda create -n ecg-denoise python=3.13 pip -y`, followed by `conda activate ecg-denoise` and `python -m pip install -r requirements.txt`. Select the same Python interpreter as the Jupyter kernel. Open the notebooks with `python -m jupyterlab`, or use `& .\.venv\Scripts\python.exe -m jupyterlab` if the virtual environment is inactive.

[GNU Make for Windows](https://sourceforge.net/projects/ezwinports/files/make-4.4.1-without-guile-w32-bin.zip/download) is a separate command-line tool. Extract the archive and add its `bin` directory to PATH, then reopen PowerShell and check `make --version`. With Scoop, `scoop install make` is also available. On systems with Windows long paths disabled, keep the repository at a short path for the PyTorch installation. On Linux and macOS, use GNU Make and an active Python environment. The deliverable was checked on Windows.

## Run the benchmark

Clone the repository with Git. The data arrays, metadata and trained weights are included. Git preserves the stored bytes of files under `data/processed/` and `results/` so their SHA-256 checks continue to pass.

Run a new comparison in a separate directory:

~~~powershell
make bench PYTHON=.venv/Scripts/python.exe BENCH_OUT=results/deneme/results.csv
~~~

For an active Python environment, you can omit `PYTHON=.venv/Scripts/python.exe`. The equivalent module entry point is `python -B -m src.benchmark --out results/deneme/results.csv`. The default `make bench` target uses `results/results.csv` and refreshes the waveform benchmark files at that destination. Use the filename `results.csv` for every in-repository benchmark and a separate directory for each run so that its metadata, figures and summaries stay together. The R-peak CSVs are updated by their own evaluation steps.

The five-method benchmark needs the following files:

| Directory | Required files |
| --- | --- |
| `data/processed/` | `clean.npy`, `noisy.npy`, `noise_ref.npy`, `rpeaks.json`, `manifest.csv`, `meta.json` |
| `results/` | `dae.pt`, `dae_training_meta.json` |

The loader checks file hashes, dataset identity, array shapes, record-level splits and the model's dataset association. The benchmark uses the same 720 held-out test pairs for each method and writes 3,600 rows. One untimed warm-up per method precedes the timed calls. Timings exclude loading, input copies and metric calculations.

| Output name | Contents |
| --- | --- |
| `results.csv` | Per-method, per-pair waveform scores and call times |
| `timing_summary.csv` | Mean and median call time and total time |
| `metric_validity.csv` | Counts of finite and non-finite values |
| `summary_method_noise_snr.csv` | Method/noise/SNR aggregates |
| `benchmark_meta.json` | Dataset, model, settings, provenance and output hashes |
| `figures/boxplot_method_noise.png` | SNR-improvement distributions by method and noise |
| `figures/line_method_snr.png` | Mean improvement by input SNR |

To regenerate the summary and both plots for a saved run, use
`python -m src.summarize --results results/klasik/results.csv`. By default,
the outputs go beside the input CSV, in `results/klasik/` in this example.
Use `--out-dir` to choose another output directory. The main `results/`
directory is reserved for `results/results.csv`. Running
`python -m src.summarize` without arguments summarizes that main run.

For a classical-only comparison, use:

~~~powershell
make bench PYTHON=.venv/Scripts/python.exe BENCH_OUT=results/klasik/results.csv BENCH_ARGS="--methods ecg_clean,bandpass,wavelet,nlms"
~~~

## Inspect a segment in Streamlit

~~~powershell
make app PYTHON=.venv/Scripts/python.exe
~~~

Without Make, run `python -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501` in the active environment.

Open [the local viewer](http://127.0.0.1:8501) and select **English** in the **Dil / Language** control. Choose a split, recording, segment, noise type, input SNR and method. The chart overlays the clean target on the noisy input and the denoised output. The viewer shows waveform metrics, MIT-BIH beat annotations and the effect of denoising on R-peak detection. Zoom changes the plotted interval. The metrics use the full window. The classical methods remain available if the DAE checkpoint is unavailable.

## Read the notebooks

| Topic | English | Türkçe |
| --- | --- | --- |
| Data preparation and spectral analysis | [01 data preparation](notebooks/01_veri_hazirlama.en.ipynb) | [01 veri hazırlama](notebooks/01_veri_hazirlama.ipynb) |
| Single-segment filter experiments | [Week 2 baseline review](notebooks/hafta2_baseline_inceleme.en.ipynb) | [Hafta 2 baseline incelemesi](notebooks/hafta2_baseline_inceleme.ipynb) |
| Training, comparisons and interpretation | [02 modeling](notebooks/02_modelleme.en.ipynb) | [02 modelleme](notebooks/02_modelleme.ipynb) |
| Exercises and controlled experiments | [03 exercises](notebooks/03_alistirmalar.en.ipynb) | [03 alıştırmalar](notebooks/03_alistirmalar.ipynb) |

Open a notebook from the repository root or the `notebooks/` directory. The English data-preparation notebook saves its exploratory arrays to `data/processed_notebook_en/`. The English modeling notebook writes new training, benchmark and detection files under `results/deneme/english_modeling/`. Its later analyses reference the recorded comparison under `results/` where indicated. Running all modeling cells includes a 15-epoch training run. The saved outputs use the recorded reference results or reproduce them from the same inputs. Elapsed times in a new run depend on the machine. The exercise notebook reads the archived dataset and results. Its comparison models and tables are created in memory.

Section 8 of the modeling notebook compares the fixed NeuroKit detector on noisy input and denoised output against the MIT-BIH annotations. Run section 6 to keep the denoised outputs in memory for section 8. Section 8 writes `rpeak_pairs.csv` and `rpeak_results.csv`. Section 8b and `python -B -m src.compare_detectors` evaluate NeuroKit, Pan–Tompkins (1985) and Hamilton (2002) on the same noisy windows. For a new command-line detector run in a separate directory, use `python -B -m src.compare_detectors --out-dir results/deneme/detectors`. R-peak and detector tables have their own evaluation steps.

## Dataset and evaluation protocol

Each 10-second segment contains 3,600 samples at 360 Hz. The clean ECG is from the MLII channel. The recipe uses the first 20 consecutive windows from each record, for 140 clean training windows and 60 clean test windows. Three noise types and four input levels give 2,400 pairs.

| Split | Records | Pairs |
| --- | --- | ---: |
| Train | 100, 101, 103, 105, 111, 113, 117 | 1,680 |
| Test | 119, 121, 123 | 720 |

Noise types are baseline wander (BW), muscle artifact (MA) and electrode motion (EM). The target SNR levels are −6, 0, 6 and 12 dB. The centered NSTDB channel 0 is added. Its paired channel 1 is scaled by the same factor and used as the NLMS reference. The generator draws separate noise windows for every pair and target SNR with seed 42. ECG records are disjoint across the splits. The noise source recordings are shared, and sampled noise windows can overlap.

The ConvDAE uses the mean and standard deviation of the noisy input for both input and target normalization. Training used Adam, MSE, a batch size of 64 and 15 epochs. The final epoch was specified before testing. R-peak matching uses the fixed NeuroKit detector, one-to-one matching within ±50 ms (18 samples) and zero edge trim. Sensitivity is TP/(TP+FN) and PPV is TP/(TP+FP). Aggregate ratios use pooled counts. A zero denominator gives NaN. Read these scores as a beat-detection comparison. RR-interval and HRV timing accuracy require separate validation.

### Noise-window overlap

Run `python -m src.audit_noise_overlap` to count each test window once using its longest intersection with any training window from the same NSTDB recording.

| Shared samples with one training window | BW (240) | MA (240) | EM (240) | Total (720) |
| --- | ---: | ---: | ---: | ---: |
| At least one | 240 | 234 | 239 | 713 |
| At least 1,800 (5 s) | 228 | 216 | 225 | 669 |

EM pairs 8 (training) and 2348 (test) share 3,599 of 3,600 raw noise samples. The three test ECG records were held out, but noise recordings are shared. These results measure performance on new ECG records under that noise sampling protocol. Overlap alone cannot establish whether the DAE memorized noise. Testing generalization to unseen noise intervals requires a separate experiment with disjoint time blocks, windows fully contained within each block, a newly trained DAE and separate validation and final test data.

Each input SNR draws its own noise excerpt. A single ECG window's four outcomes therefore reflect both noise level and excerpt. Section 4 of the data-preparation notebook illustrates the controlled case by scaling one fixed MA excerpt.

## Recorded results

Each noise column gives **mean SNR improvement in dB across 240 test pairs**. Mean call time is per 10-second segment.

| Method | BW | MA | EM | Mean time (ms) |
| --- | ---: | ---: | ---: | ---: |
| `ecg_clean` | 5.38 | 2.90 | −0.02 | 3.29 |
| `bandpass` | **7.22** | 2.98 | 0.53 | 3.10 |
| `wavelet` | 4.11 | 1.74 | 0.27 | 1.39 |
| `nlms` | 0.27 | −1.63 | −2.43 | 48.34 |
| `dae` | 3.79 | **3.72** | **2.99** | 6.05 |

Bandpass leads BW. DAE leads the aggregate MA and EM results. The ranking also changes with input level. On MA, bandpass leads at 6 and 12 dB, and DAE leads at −6 and 0 dB. EM overlaps the ECG's frequency range. The [English noise analysis](results/noise_type_analysis.en.md) relates this overlap to the observations in the separate 27 October 2026 run. The [original report](results/reports/noise_type_analysis.2026-10-27.md), two noise tables and the spectrum figure match `output_sha256` in the [analysis metadata](results/noise_analysis_meta.json). The `published_report_sha256` field identifies the edited Turkish and English editions. The historical input CSV is identified by `results_sha256`. That original CSV is unavailable in this repository, so the six published artifacts can be verified but the historical run cannot be reconstructed from its exact input here. The published main benchmark CSV comes from a different run.

Mean SNR improvement over all conditions is 3.58 dB for bandpass and 3.50 dB for DAE. The DAE leads both aggregate R-peak metrics (95.35% sensitivity and 89.88% PPV versus 91.97% and 84.65% for bandpass). Its train-to-test mean SNR improvement falls from 5.48 to 3.50 dB. That generalization gap is consistent with overfitting and may also reflect differences between ECG records and the shared noise sources.

[Distribution plot](results/figures/en/boxplot_method_noise.png) · [SNR curves](results/figures/en/line_method_snr.png) · [Training loss](results/figures/en/dae_training_loss.png) · [Detector comparison](results/figures/en/detector_comparison.png) · [Test spectra](results/figures/en/noise_spectrum_test.png)

## Regenerate data and train a new model

Treat generation and training as a new experiment. The delivered inputs are sufficient to reproduce the benchmark with the saved checkpoint.

1. With PhysioNet access, run `make data`. Its default destination is `data/processed_candidate/`. [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) · [NSTDB](https://physionet.org/content/nstdb/1.0.0/)
2. Use a separate working copy for a new dataset/model pairing, preferably with the archived assets kept intact. Use the six generated dataset files together. A change in manifest line endings or decimal serialization can change the package identity even if the signal arrays match. The released checkpoint requires the exact recorded package. The original noise-window endpoint rule remains `last_noise_start_inclusive=false`.
3. Run the [English modeling notebook](notebooks/02_modelleme.en.ipynb) through section 5. Its new checkpoint, history and metadata are written to `results/deneme/english_modeling/`. Follow with the benchmark section to evaluate that matching pair. For the CLI, pass the new checkpoint and metadata explicitly using `--checkpoint` and `--training-meta` through `BENCH_ARGS`. Check available options with `python -B -m src.benchmark --help`.
4. Update the interpretation when reporting any newly measured results. R-peak summaries and archived noise analysis are tied to their own recorded data and runs.

## Repository layout

| Path | Purpose |
| --- | --- |
| `README.md` and `README.en.md` | Turkish and English navigation and setup |
| `PROJE.md` and `PROJE.en.md` | Project plan and English counterpart |
| `Makefile` and `requirements.txt` | Standard commands and Python dependencies |
| `data/raw/` and `data/processed/` | Local WFDB inputs when present and the verified dataset |
| `notebooks/` | Four notebook pairs by subject |
| `src/` | Shared data, denoising, metric and reporting modules |
| `tests/` | Numerical, protocol, viewer and language-switch tests |
| `results/` | Checkpoint, recorded benchmark and detector tables, figures and reports |
| `app.py` | Streamlit viewer in Turkish and English |

The PhysioNet attribution and ODC-By 1.0 terms apply to the source data. The project does not specify a separate software license for its code.

## Verification

Partial method selections require a separate `--out`, even when the published result path is supplied explicitly. Both `make data` and `python -m src.make_dataset` default to `data/processed_candidate`. Replacing the released package requires both `--out data/processed` and `--replace-published`.

After a new waveform run, regenerate the beat tables before using them alongside it. The DOCX/PDF reports are snapshots. In an independent Linux rerun of Hamilton, pooled TP/FP/FN agreed with the archive but counts differed for 35 pairs across 10 of 12 conditions. The largest condition-level PPV difference was about 1.43 percentage points. New detector metadata records the OS, architecture and numerical package versions. The cause of the difference is unresolved.

~~~powershell
make test PYTHON=.venv/Scripts/python.exe
make bench PYTHON=.venv/Scripts/python.exe BENCH_OUT=results/deneme/run_1/results.csv
make bench PYTHON=.venv/Scripts/python.exe BENCH_OUT=results/deneme/run_2/results.csv
~~~

Without Make, run `python -B -m unittest discover -s tests -v`.

The initial project brief called for producing results from scratch. In the [current release plan](PROJE.en.md), the one-command step recomputes the waveform benchmark from the supplied dataset and checkpoint. Data generation, training and R-peak evaluation are separate steps.

In §§9.5–9.6 of the modeling notebook, CPU convolution kernels can produce small differences in float32 DAE inference. Across 720 pairs, the largest SNR difference measured with two alternative CPU execution paths was 0.00000081 dB. A Linux comparison reported approximately 0.0000013 dB. DAE output SNR and SNR improvement use an absolute tolerance of 0.000002 dB. DAE PRD uses a relative tolerance of 0.00000025 and an absolute tolerance of 0.0000001. Other waveform comparisons use relative and absolute tolerances of 0.0000001. Dataset and checkpoint hashes and the per-pair NeuroKit TP/FP/FN counts in §9.5 must match exactly.

Compare method and pair IDs and waveform scores across runs. Use call times as measurements specific to each execution. The verification metadata records the hashes and provenance of each run. English and Turkish application labels use the same internal IDs and metric values.

