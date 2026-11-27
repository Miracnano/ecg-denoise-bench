# ECG Denoising Benchmark Project Plan

[English README](README.en.md) · [Türkçe proje planı](PROJE.md)

**Duration** 4 weeks  
**Deliverable** A repository with one-command execution, a results table, figures and a small Streamlit viewer  
**Mentor** Ömer Yalçın, with a 30-minute weekly check-in

## 1. Project goal

Breathing, muscle activity, electrode motion and mains interference can distort ECG recordings. These artifacts make R peaks harder to detect and can affect analyses based on beat timing, including heart-rate variability (HRV).

> How well do classical denoising methods and a small neural network perform across different types and levels of ECG noise?

Build a reproducible benchmark for bandpass filtering, wavelet thresholding, adaptive filtering and a small autoencoder. The same interface will support later research comparisons with models such as transformers and diffusion models. A Streamlit viewer will display individual examples and their scores.

## 2. Dataset

The benchmark uses open PhysioNet recordings. See the [processed dataset attribution](data/processed/README%28processed%29.en.md) for source and license details.

### 2.1 MIT-BIH Arrhythmia Database

The [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) is the clean-signal source. It contains 48 half-hour, two-channel recordings at **360 Hz**, with signals in mV. Leads commonly include MLII and a chest lead. Beat annotations provide locations and beat types. The project uses their locations as a reference for R-peak detection.

Use the first channel (MLII) of records `100, 101, 103, 105, 111, 113, 117, 119, 121, 123`.

### 2.2 MIT-BIH Noise Stress Test Database

The [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/) (NSTDB) supplies three half-hour noise recordings. Each has two channels at 360 Hz.

- `bw` is baseline wander, a slow shift associated with breathing or motion, concentrated below 1 Hz.
- `ma` is muscle artifact, intermittent broadband EMG interference.
- `em` is electrode motion artifact. Its waveform can resemble QRS events, making separation difficult.

Add these noise signals to clean ECG at controlled intensities. Save the resulting clean/noisy pairs.

### 2.3 Read the data

~~~python
import wfdb

rec = wfdb.rdrecord('100', pn_dir='mitdb')      # ECG signal
ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')  # Beat annotations
bw = wfdb.rdrecord('bw', pn_dir='nstdb')       # Noise signal
~~~

## 3. Concepts for Week 1

Be prepared to explain each concept in a paragraph before using it in the implementation.

| Concept | Meaning | Project use |
| --- | --- | --- |
| Sampling rate (fs) | Samples per second, 360 Hz here | Choose filters and convert seconds to samples |
| P–QRS–T waves | Beat components, with the R peak typically prominent | Check R-peak detection |
| SNR (dB) | Log ratio of signal power to noise power | Control noise intensity |
| Bandpass filter | Passes a frequency band, 0.5-40 Hz in the project filter | Filtering baselines, alongside ecg_clean |
| Wavelet transform | Represents a signal at different times and scales | Baseline 2 |
| Adaptive filter (LMS or NLMS) | Updates its coefficients from a noise reference | Baseline 3 |
| Denoising autoencoder | Learns the clean output from noisy inputs | Model 5 |
| RMSE, PRD and correlation | Ways to compare an output with the clean target | Results table |

## 4. Weekly plan

### Week 1 Prepare the data and run the first baseline

1. Install `numpy scipy pandas matplotlib wfdb PyWavelets neurokit2 streamlit torch` as part of the project environment.
2. Read and run the [data-preparation notebook](notebooks/01_veri_hazirlama.en.ipynb). Focus on SNR and adding noise.
3. Plot BW, MA and EM separately and examine their FFT or Welch spectra against clean ECG.
4. Add MA at 6 dB input SNR. Overlay the noisy and clean signals.
5. Use `nk.ecg_clean` and calculate the first SNR improvement for comparison.

Inspect the installed `ecg_clean` implementation and its filter cutoffs. Read the MIT-BIH annotation symbols, including `N` for normal beats and `V` for premature ventricular beats. Describe where the energy of each noise recording is concentrated.

**Deliverable** Plots, short observations and the first `ecg_clean` scores.

### Week 2 Generate data and implement the classical baselines

1. Put segment and pair creation in `src/make_dataset.py`. Cut 10-second windows, add three noise types at −6, 0, 6 and 12 dB, use a fixed seed and save the arrays and manifest. The benchmark reads its verified package from `data/processed/`.
2. Expose the four methods in `src/baselines.py` through the shared interface.
   
   ~~~python
   def denoise_nk(x, fs): ...  # NeuroKit2 library reference
   def denoise_bandpass(x, fs): ...
   def denoise_wavelet(x, fs): ...
   def denoise_nlms(x, fs, ref): ...
   ~~~
3. Try all four on one segment and plot the input and each output.

Compare the 0.5 and 40 Hz cutoffs with 0.05 and 100 Hz alternatives. Check the phase and waveform differences between one-way and forward-backward filters. Compare wavelet families such as `db4` and `sym8`. Examine how NLMS responds to step size `mu` and filter length `M`. The [Week 2 notebook](notebooks/hafta2_baseline_inceleme.en.ipynb) documents the single-segment trials.

**Deliverable** Working `make_dataset.py` and `baselines.py`.

### Week 3 Train and compare methods

1. Implement the common metrics in `src/metrics.py` using §6.
2. Run the [modeling notebook](notebooks/02_modelleme.en.ipynb) and train a small 1D denoising autoencoder.
3. Implement `src/benchmark.py` to run every method on all test pairs and save per-pair results and mean call times.
4. Summarize by method, noise type and SNR and draw distribution plots.
5. Compare `neurokit2` R peaks against MIT-BIH annotations before and after denoising. Report sensitivity and PPV.
6. Compare the `neurokit`, `pantompkins1985` and `hamilton2002` detector options on the same noisy signals.

Discuss which methods lead in each noise type, which exceed the reference, why EM is difficult, how rankings change at −6 dB, how R-peak results relate to SNR and how train and test autoencoder results differ.

**Deliverable** `results.csv`, figures and a short interpretation.

### Week 4 Prepare the viewer and repository

1. Build `app.py` with record, noise, SNR and method selections and before/after waveforms and metrics.
2. Document setup, `make bench`, the directory layout and results in the README.
3. Include function docstrings and `requirements.txt`. Remove unused notebook cells.
4. Prepare a 10-minute presentation on the work, findings and challenges.

**Deliverable** A repository ready to share.

## 5. Planned directory structure

The tree reflects the original project plan. The [English README](README.en.md) lists the delivered notebooks, additional reports and language versions.

~~~text
ecg-denoise-bench/
├── README.md
├── PROJE.md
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

Let `c` be the clean signal, `y` the denoised output, `n` the noisy input and `N` the number of samples.

- **SNR (dB)** `10 * log10(sum(c^2) / sum((c - y)^2))`
- **SNR improvement** `SNR(c, y) - SNR(c, n)`, the primary comparison metric.
- **RMSE** `sqrt(mean((c - y)^2))` in mV.
- **PRD (%)** `100 * sqrt(sum((c - y)^2) / sum(c^2))`, the percent root-mean-square difference relative to the target.
- **Correlation** Pearson `r(c, y)`.
- **R peaks** Count one-to-one matches within ±50 ms (18 samples). Sensitivity is `TP / (TP + FN)` and PPV is `TP / (TP + FP)`.

## 7. Denoising interface

The benchmark calls all methods through this interface:

~~~python
def denoise_xxx(x: np.ndarray, fs: int, **kwargs) -> np.ndarray:
    """Return a denoised array of the same length as the input float32 segment."""
~~~

NLMS takes the reference through `ref`. The library reference `denoise_nk` calls `nk.ecg_clean(x, sampling_rate=fs)`.

## 8. Reading and research

### Week 1

1. PhysioNet's MIT-BIH and NSTDB pages in §2, especially the description of noise addition.
2. Moody GB and Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Engineering in Medicine and Biology Magazine, 2001.
3. Moody GB, Muldrow WE and Mark RG. *A noise stress test for arrhythmia detectors.* Computers in Cardiology, 1984.
4. [WFDB Python documentation](https://wfdb.readthedocs.io).
5. [NeuroKit2 documentation](https://neurokit2.readthedocs.io), especially `ecg_clean` and `ecg_peaks`.

### Weeks 2 and 3

6. Chatterjee S et al. *Review of noise removal techniques in ECG signals.* IET Signal Processing, 2020.
7. Pan J and Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Transactions on Biomedical Engineering, 1985.
8. [PyWavelets documentation](https://pywavelets.readthedocs.io) and its wavelet denoising examples.
9. Xiong P et al. *ECG signal enhancement based on improved denoising auto-encoder.* Engineering Applications of Artificial Intelligence, 2016.
10. Arsene CTC, Hankins R and Yin H. *Deep learning models for denoising ECG signals.* EUSIPCO, 2019.

### Further reading

11. Li H et al. *DeScoD-ECG: Deep score-based diffusion model for ECG baseline wander and noise removal.* IEEE Journal of Biomedical and Health Informatics, 2023.
12. Makowski D et al. *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behavior Research Methods, 2021.

Write notes on the use of PRD in ECG research, physical sources of a noise reference, segment-wise versus global input normalization, and why the split uses whole records.

## 9. Acceptance criteria

- [ ] A clean clone can install dependencies and reproduce the benchmark with `make bench`.
- [ ] A fixed seed gives identical comparison fields across two runs. Timing measurements can vary.
- [ ] The NeuroKit2 reference, three classical methods and one autoencoder share an interface.
- [ ] Result rows include method, noise, SNR, record, segment, metrics and timing.
- [ ] A distribution plot by noise and a line plot by input SNR are included.
- [ ] Before/after R-peak results are included.
- [ ] The Streamlit viewer works.
- [ ] The README explains the project and how to run it.

## 10. Scope

Diffusion, transformer and Mamba models are future research. Embedded or real-time operation and collecting new recordings are outside this project. Use weekly check-ins to raise blockers after initial investigation.

