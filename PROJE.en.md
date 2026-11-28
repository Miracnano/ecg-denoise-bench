# ECG Denoising Benchmark

I want to compare ECG denoising methods under a shared protocol across different types of noise and input SNR levels. My four-week plan starts with exploring the recordings and ends with publishing the results and a Streamlit viewer for individual segments. The repository guide covers setup, usage and the recorded results. [README](README.en.md) · [Türkçe proje planı](PROJE.md)

## 1. Project goal

Breathing, muscle activity, electrode motion and power-line interference can distort ECG recordings. These artifacts make R peaks harder to detect and complicate analyses that depend on beat timing, including heart rate variability (HRV).

I plan to compare bandpass, wavelet and adaptive filters and a small convolutional denoising autoencoder against the NeuroKit2 `ecg_clean` reference. I will run each method on the same test pairs and measure both agreement with the clean waveform and changes in R-peak detection.

The benchmark should run with a single command and report its results in tables and figures. The Streamlit viewer will let me inspect individual segments alongside the aggregate results. The common method interface will also support future comparisons with diffusion and transformer models under the same conditions.

## 2. Datasets

I will use PhysioNet for the ECG recordings, beat annotations and noise signals. The data package documentation identifies the sources, citations and license. [Processed dataset documentation](data/processed/README%28processed%29.en.md)

### 2.1 MIT-BIH Arrhythmia Database

- The clean ECG source contains 48 two-channel, 30-minute recordings sampled at **360 Hz** and expressed in mV. The leads commonly include MLII and either V1 or V5. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
- I selected records `100, 101, 103, 105, 111, 113, 117, 119, 121, 123`. I will use the first channel (MLII).
- The annotations mark beat locations and types. I will use the annotated locations as my reference for R-peak detection.

### 2.2 MIT-BIH Noise Stress Test Database

NSTDB provides three noise recordings collected under real-world conditions. Each is 30 minutes long and has two channels sampled at 360 Hz. [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/)

| Code | Noise type | Characteristics |
| --- | --- | --- |
| `bw` | Baseline wander | Slow drift associated with breathing and movement. Its energy is concentrated below 1 Hz. |
| `ma` | Muscle artifact | Intermittent, broadband EMG interference associated with muscle contractions. |
| `em` | Electrode motion | An artifact produced by electrode movement that can resemble a QRS complex. |

I will add these noise signals at controlled SNR levels to create paired clean and noisy ECG windows.

### 2.3 Data access

I will read the signals and beat annotations with `wfdb` in Python.

~~~python
import wfdb

rec = wfdb.rdrecord('100', pn_dir='mitdb')         # ECG signal
ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')     # Beat annotations
bw = wfdb.rdrecord('bw', pn_dir='nstdb')          # Noise recording
~~~

## 3. Concepts for the first week

Before implementation, I will write a short paragraph on each concept and how it applies to the project.

| Concept | Meaning | Project use |
| --- | --- | --- |
| Sampling frequency (`fs`) | Samples per second. The recordings use 360 Hz. | Filter design and conversion from time to samples |
| P–QRS–T waves | The waves and complexes in an ECG beat. The R peak is typically prominent. | Locating R peaks |
| SNR (dB) | The logarithmic ratio of signal power to noise power | Setting the added noise level |
| Bandpass filter | A filter that passes a selected frequency range | Comparing the 0.5–40 Hz filter and interpreting the reference filtering |
| Wavelet transform | A representation of a signal at different scales | Wavelet-based denoising |
| Adaptive filter (LMS / NLMS) | A filter that updates its coefficients using a noise reference | Evaluating NLMS |
| Denoising autoencoder | A neural network trained to estimate a clean signal from a noisy input | The small 1D CNN model |
| RMSE, PRD and correlation | Measures of agreement between the output and the clean reference | Comparing methods in the results table |

## 4. Four-week roadmap

### Week 1 — Explore the data and establish the reference

I will spend the first two to three days exploring the ECG and noise recordings. Existing tools will handle ECG loading and R-peak detection so I can focus on SNR and noise injection.

1. Set up Python with `numpy`, `scipy`, `pandas`, `matplotlib`, `wfdb`, `PyWavelets`, `neurokit2`, `streamlit` and `torch`.
2. Run the data preparation notebook from start to finish and review each cell, especially SNR calculation and noise injection. [Data preparation notebook](notebooks/01_veri_hazirlama.en.ipynb)
3. Plot `bw`, `ma` and `em` separately. Use FFT or Welch spectra to locate the energy of each noise signal and its overlap with clean ECG.
4. Add `ma` noise at **6 dB** input SNR and overlay the clean signal and noisy input.
5. Run `nk.ecg_clean` and calculate the first SNR improvement as the reference for the other methods.

I will inspect the default `ecg_clean` implementation to identify its filters and cutoff frequencies. I will also summarize the MIT-BIH beat symbols, including `N` for a normal beat and `V` for a premature ventricular beat.

**Week output** Signal and spectrum plots, short observations and the first `ecg_clean` SNR improvement values.

### Week 2 — Generate the data and implement the classical methods

My goal is to move data preparation into a repeatable script and compare all four baseline methods on the same segment.

1. Move the notebook’s data generation logic to `src/make_dataset.py`. Cut 10-second windows and pair each with three noise types at four SNR levels (−6, 0, 6 and 12 dB). Use a fixed seed and prepare the `.npy` arrays and `manifest.csv`. The verified data package used by the benchmark will live under `data/processed/`.
2. Implement the four methods in `src/baselines.py` with a shared input and output convention.

   ~~~python
   def denoise_nk(x, fs): ...          # NeuroKit2 reference method
   def denoise_bandpass(x, fs): ...
   def denoise_wavelet(x, fs): ...
   def denoise_nlms(x, fs, ref): ...
   ~~~

3. Run the four methods on one segment and plot the waveforms before and after denoising.

**Filter settings**

- How do the 0.5 and 40 Hz bandpass cutoffs affect the signal? What changes when I lower the bottom cutoff to 0.05 Hz or raise the top cutoff to 100 Hz?
- How do `filtfilt` and `lfilter` differ? How does the phase delay of one-way filtering appear in the plot?
- How well do wavelet families such as `db4` and `sym8` preserve the ECG waveform?
- How do the NLMS step size `mu` and filter length `M` affect the output?

**Week output** Working `make_dataset.py` and `baselines.py` files and single-segment comparison plots.

### Week 3 — Train the model and compare methods

I will evaluate all methods with shared metrics and interpret waveform quality alongside beat detection.

1. Implement the formulas from section 6 in `src/metrics.py`.
2. Train a small 1D convolutional denoising autoencoder. [Modeling notebook](notebooks/02_modelleme.en.ipynb)
3. Run every method on all test pairs through `src/benchmark.py`. Save per-pair results to `results/results.csv` and record the average runtime per method.
4. Summarize results by method, noise type and input SNR, and show distributions in box plots.
5. Compare the R peaks detected by `neurokit2` before and after denoising with the MIT-BIH annotations. Report sensitivity and PPV.
6. Compare the `neurokit`, `pantompkins1985` and `hamilton2002` options for `nk.ecg_peaks` on the same noisy segments to assess sensitivity to noise.

**Interpreting the results**

- Which methods lead for each noise type? What features make electrode motion artifact difficult to separate?
- Under which conditions do the methods outperform `nk.ecg_clean`? What explains the conditions where the reference leads?
- Does the ranking change as input SNR decreases, particularly at −6 dB?
- Does the method with the highest SNR improvement also lead in R-peak detection? What accounts for differences between the two measures?
- How large is the difference between autoencoder performance on the training and test records? What does this gap suggest about overfitting?

**Week output** `results.csv`, comparison figures and a one-page interpretation.

### Week 4 — Build the viewer and prepare the repository

In the final week I will focus on making the benchmark easy to run, individual segments easy to inspect and the repository clear to a new reader.

1. Build the Streamlit viewer in `app.py` with controls for the record, noise type, input SNR and method. Show waveforms and metrics before and after denoising.
2. Document setup, the single-command `make bench` workflow, the directory layout and key results in `README.md`.
3. Review function docstrings, remove unused notebook cells and maintain `requirements.txt`.
4. Prepare a 10-minute presentation covering the methods, findings and practical challenges.

**Week output** A repository ready to share on GitHub with setup and usage documented.

## 5. Planned directory structure

The tree shows the core structure I planned for the first version. The repository guide describes the current layout and how to run it. [README](README.en.md)

~~~text
ecg-denoise-bench/
├── README.md
├── PROJE.md                 (Turkish roadmap)
├── requirements.txt
├── Makefile                 (make data / make bench / make app)
├── data/
│   ├── raw/                 (local WFDB downloads)
│   └── processed/           (clean.npy, noisy.npy, noise_ref.npy, manifest.csv)
├── notebooks/
│   ├── 01_veri_hazirlama.ipynb
│   └── 02_modelleme.ipynb
├── src/
│   ├── make_dataset.py
│   ├── baselines.py
│   ├── model.py             (autoencoder)
│   ├── metrics.py
│   └── benchmark.py
├── results/
│   ├── results.csv
│   └── figures/
└── app.py                   (Streamlit)
~~~

## 6. Metric definitions

Let `c` be the clean reference, `y` the denoised output, `n` the noisy input and `N` the sample count. SNR improvement is my main comparison metric.

| Metric | Formula |
| --- | --- |
| SNR (dB) | `SNR(c, y) = 10 * log10( sum(c^2) / sum((c - y)^2) )` |
| SNR improvement | `SNR_imp = SNR(c, y) - SNR(c, n)` |
| RMSE | `sqrt( mean((c - y)^2) )` |
| Percentage root mean square difference (PRD, %) | `100 * sqrt( sum((c - y)^2) / sum(c^2) )` |
| Pearson correlation | `r(c, y)` |

I will match each detected R peak to a reference annotation within ±50 ms (18 samples at 360 Hz). Sensitivity is `TP / (TP + FN)` and positive predictive value (PPV) is `TP / (TP + FP)`.

## 7. Common method interface

I will use a shared interface so the benchmark can call each method in the same way.

~~~python
def denoise_xxx(x: np.ndarray, fs: int, **kwargs) -> np.ndarray:
    """Denoise a float32 input of shape (N,) and return a signal of the same length."""
~~~

NLMS receives the corresponding noise reference through the `ref` keyword argument. The `denoise_nk` adapter exposes `nk.ecg_clean(x, sampling_rate=fs)` through the common interface.

## 8. Reading and research

### Week 1 — Data and tools

1. Dataset descriptions, with particular attention to the NSTDB noise injection protocol. [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) · [NSTDB](https://physionet.org/content/nstdb/1.0.0/)
2. Moody GB and Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol Mag, 2001.
3. Moody GB, Muldrow WE and Mark RG. *A noise stress test for arrhythmia detectors.* Computers in Cardiology, 1984.
4. Signal and annotation readers. [WFDB Python documentation](https://wfdb.readthedocs.io/)
5. The `ecg_clean` and `ecg_peaks` methods. [NeuroKit2 documentation](https://neurokit2.readthedocs.io/)

### Weeks 2 and 3 — Methods

6. Chatterjee S et al. *Review of noise removal techniques in ECG signals.* IET Signal Processing, 2020. My starting point for the classical methods.
7. Pan J and Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Transactions on Biomedical Engineering, 1985.
8. Wavelet denoising examples. [PyWavelets documentation](https://pywavelets.readthedocs.io/)
9. Xiong P et al. *ECG signal enhancement based on improved denoising auto-encoder.* Engineering Applications of Artificial Intelligence, 2016.
10. Arsene CTC, Hankins R and Yin H. *Deep learning models for denoising ECG signals.* EUSIPCO, 2019.

### Further reading

11. Li H et al. *DeScoD-ECG: Deep score-based diffusion model for ECG baseline wander and noise removal.* IEEE Journal of Biomedical and Health Informatics, 2023. An example of a model family for future comparisons.
12. Makowski D et al. *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behavior Research Methods, 2021.

### Questions for my research notes

- Why is PRD used more often than RMSE in the ECG literature?
- How can I obtain a noise reference for adaptive filtering in practice? When would an accelerometer or a second electrode be useful?
- What does input normalization change for a denoising autoencoder? How do per-segment and global normalization compare?
- What risk of leakage does splitting by ECG record reduce compared with splitting by segment?

## 9. Success criteria

- A clean `git clone` can reproduce the benchmark results with `pip install -r requirements.txt` and `make bench`.
- With a fixed seed and the same data, model and environment, two independent benchmark runs reproduce the method and test-pair matches and metric values. Runtimes are measured in each run.
- The `ecg_clean` reference, three classical filters and the autoencoder use a common interface.
- Each row in `results.csv` includes the method, noise type, SNR level, record, segment, waveform metrics and runtime.
- At least two figures present the results. A box plot compares methods by noise type and a line plot compares results across input SNR levels.
- The R-peak table shows results before and after denoising.
- The Streamlit viewer displays the waveforms and metrics for an individual segment.
- The README explains the project and how to run it to a new reader.

## 10. Out of scope

- Implementing diffusion, transformer and Mamba-based methods
- Real-time or embedded operation
- Collecting new recordings
