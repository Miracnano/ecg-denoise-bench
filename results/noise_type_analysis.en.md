# Denoising performance by noise type and the difficulty of electrode motion

[English README](../README.en.md) · [Türkçe](noise_type_analysis.md)

This interpretation covers the **27 October 2026** benchmark. Its recorded dataset ID is `86ef862f1132266b431dca8596ea512b0822390caf658fc44b0e9b3ede412b6e`. The analyzed `results.csv` had SHA-256 `2ce51f71e6da3ef4d8b6b6baf7e740bcf4a5dda6fdf022a13eb3d6cbf6ade351`. Reassess the interpretation if the benchmark or its settings change.

## Metric and scope

The primary comparison is **mean SNR improvement**. Beat detection is evaluated separately. Records 119, 121 and 123 contribute 60 distinct clean 10-second segments. Each method sees 720 noisy pairs, 240 per noise type and 60 per noise/SNR condition. The four input levels have equal weight within a noise type. These are descriptive comparisons of three records. Each SNR condition uses independently selected noise windows, so changing the level also changes the sampled interference.

## 1. Performance by noise type

| Method | BW | MA | EM |
| --- | ---: | ---: | ---: |
| ecg_clean | +5.38 | +2.90 | −0.02 |
| bandpass | +7.22 | +2.98 | +0.53 |
| wavelet | +4.11 | +1.74 | +0.27 |
| nlms | +0.27 | −1.63 | −2.43 |
| dae | +3.79 | +3.72 | +2.99 |

Entries are mean improvement in dB.

- **BW.** Bandpass leads at +7.22 dB, followed by `ecg_clean` at +5.38 dB. It leads at all four levels. At 12 dB its mean is still −0.74 dB.
- **MA.** DAE leads overall at +3.72 dB and at −6 and 0 dB. Bandpass leads at 6 and 12 dB. `ecg_clean` (+2.90 dB) and bandpass (+2.98 dB) are close overall.
- **EM.** DAE leads at +2.99 dB. Bandpass and wavelet have smaller gains, `ecg_clean` is close to zero, and NLMS loses 2.43 dB.

Bandpass on BW and DAE on EM also lead on each test record individually when levels are pooled. On MA, `ecg_clean` leads on record 119. The rankings depend on the conditions and metric.

## 2. EM at different input levels

| Input SNR | ecg_clean | bandpass | wavelet | nlms | dae |
| --- | ---: | ---: | ---: | ---: | ---: |
| −6 dB | +2.43 | +2.32 | +3.97 | +2.52 | +8.66 |
| 0 dB | +1.87 | +2.07 | +2.84 | +0.28 | +5.62 |
| 6 dB | −0.21 | +0.51 | −0.43 | −3.57 | +1.49 |
| 12 dB | −4.17 | −2.76 | −5.32 | −8.94 | −3.82 |

At −6 dB, DAE gains +8.66 dB versus +2.32 dB for bandpass. At 12 dB all means are negative and bandpass has the smallest decrease, −2.76 dB. The proportions of EM pairs that worsen are 26.25% for DAE, 33.33% for bandpass, 41.25% for `ecg_clean`, 40% for wavelet and 63.33% for NLMS.

## 3. Power spectra in the actual test windows

[Notebook 01 §3b](../notebooks/01_veri_hazirlama.en.ipynb) examines the first 60 seconds of the noise recordings. Here, use the actual 10-second test windows. Estimate the added noise with `noisy[pair_id] - clean[clean_idx]`. Welch PSD is computed per window from this difference, with band shares normalized per window and averaged equally.

| Signal | Windows | Below 0.5 Hz | 0.5–40 Hz | Above 40 Hz |
| --- | ---: | ---: | ---: | ---: |
| clean | 60 | 9.40% | 90.44% | 0.16% |
| bw | 240 | 95.70% | 4.10% | 0.20% |
| ma | 240 | 65.67% | 31.56% | 2.77% |
| em | 240 | 41.65% | 58.21% | 0.14% |

The parameters are 360 Hz, Hann window, `nperseg=2048`, `noverlap=1024`, `detrend=False` and density scaling. The frequency spacing is 0.17578125 Hz. The [normalized spectrum plot](figures/en/noise_spectrum_test.png) averages unit-area PSDs, so curve heights express frequency distribution. A Butterworth transition band is gradual and its effect cannot be read directly from these percentages.

- **BW.** About 95.70% is below 0.5 Hz. This is consistent with the benefit of the high-pass stage.
- **MA.** About 31.56% lies inside the ECG band. A lower-frequency component can be attenuated, while the overlapping part is harder to separate by frequency alone. NSTDB names describe the dominant artifact.
- **EM.** Its 58.21% share in 0.5–40 Hz overlaps the band holding 90.44% of clean ECG power. Stronger cutoffs can affect the target as well.

Duration, window selection, DC handling and aggregation differ from the first-60-second comparison. PSD shows spectral overlap, while time-domain shape and the cause of individual errors need separate analysis.

## 4. Why electrode motion is difficult

Electrode motion can produce beat-like waveforms and is difficult to remove with simple filters. [NSTDB description](https://physionet.org/content/nstdb/1.0.0/)

1. **Bandpass and ecg_clean.** Interference in the ECG band can pass through a filter. Stronger attenuation can also remove ECG components. The 0.5–40 Hz forward-backward Butterworth filter and NeuroKit2's separate cleaning pipeline show limited mean gains on EM under these conditions.
2. **Wavelet.** The code applies a universal soft threshold to detail coefficients and removes the coarse approximation. Large artifacts may survive and small ECG coefficients can shrink. Soft thresholding also reduces the magnitude of retained coefficients. [PyWavelets thresholding documentation](https://pywavelets.readthedocs.io/en/latest/ref/thresholding-functions.html)
3. **NLMS.** The reference is a second NSTDB channel, and prediction quality depends on its relation to the added channel. Coefficients restart for each 10-second segment. A weak reference, adaptation transients or subtraction of ECG structure can help explain the observed negative mean. The score does not distinguish those causes.
4. **Autoencoder.** Learned waveform patterns are consistent with gains on low-SNR EM. The negative result at 12 dB shows that some distortion remains possible. The benchmark does not isolate the model's mechanism or measure clinical effectiveness.

The source channels can contain mixtures of artifacts. In particular, EM can include baseline wander and muscle components. [WFDB NST documentation](https://physionet.org/physiotools/wag/nst-1.htm)

## 5. Negative improvement

`SNR_imp < 0` means total squared error against the target increased. It includes residual noise and method-induced distortion. On relatively clean input, the method's changes can outweigh the reduction of noise. Every method/noise mean at 12 dB is negative in this run. The averages include the negative scores as measured.

## Findings

Bandpass leads BW, and DAE leads the pooled MA and EM results. EM overlaps the frequency range of the ECG and can mimic beats. The DAE still shows a sizeable gain on low-SNR EM. Read each mean alongside input SNR and the proportion of worsened pairs. This archived comparison uses fixed settings and does not assess train/test generalization.

