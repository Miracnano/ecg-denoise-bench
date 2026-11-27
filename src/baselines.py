
"""ECG gürültü giderme için dört klasik referans yöntem.

Her işlev tek bir 1-D segment alır ve aynı uzunlukta float32 segment döndürür.
Bu modül veri yüklemez, grafik çizmez veya dosya kaydetmez.
"""

import numpy as np
import neurokit2 as nk
import pywt
from scipy import signal as sps
import warnings

def denoise_nk(x, fs):
    """NeuroKit2'nin varsayılan ECG temizleme yöntemini uygula."""
    # Benchmark ve modelleme defteri bu yöntemi (x, fs) imzasıyla çağırır.
    return np.asarray(
        nk.ecg_clean(x, sampling_rate=fs, method="neurokit"),
        dtype=np.float32,
    )


def denoise_bandpass(x, fs, low=0.5, high=40.0, order=4):
    """Butterworth bant geçiren filtreyi ileri ve geri uygula."""
    sos = sps.butter(order, [low, high], btype="band", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x).astype(np.float32)




def denoise_wavelet(x, fs, wavelet="sym8", level=8,
                    remove_baseline=True, mode="soft"):
    """Bir ECG penceresine dalgacık ayrıştırması ve eşikleme uygula."""
    x = np.asarray(x)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError(
            "x, boş olmayan ve sonlu değerli bir 1-D dizi olmalı."
        )
    if (
        isinstance(level, (bool, np.bool_))
        or not isinstance(level, (int, np.integer))
        or level < 1
    ):
        raise ValueError("level pozitif tam sayı olmalı.")

    max_level = pywt.dwt_max_level(len(x), wavelet)
    if max_level < 1:
        raise ValueError("Segment, seçilen wavelet için çok kısa.")

    effective_level = min(level, max_level)
    if effective_level != level:
        warnings.warn(
            f"{wavelet}: istenen seviye={level}, "
            f"etkin seviye={effective_level}.",
            UserWarning,
            stacklevel=2,
        )

    coeffs = pywt.wavedec(x, wavelet, level=effective_level)
    cA, details = coeffs[0], coeffs[1:]

    sigma = np.median(np.abs(details[-1])) / 0.6745
    lam = sigma * np.sqrt(2 * np.log(len(x)))

    # Sıfır eşikte soft threshold'un 0/0 üretmesini önle.
    if lam == 0 and mode in {"soft", "hard", "garrote", "garotte"}:
        details = [d.copy() for d in details]
    else:
        details = [pywt.threshold(d, lam, mode=mode) for d in details]

    if remove_baseline:
        cA = np.zeros_like(cA)

    y = pywt.waverec([cA] + details, wavelet)
    y = y[:len(x)].astype(np.float32)

    if y.shape != x.shape or not np.isfinite(y).all():
        raise ValueError("Wavelet geçersiz çıktı üretti.")

    return y



def denoise_nlms(x, fs, ref, mu=0.05, M=32, eps=1e-6):
    """Eşleşen gürültü referansını kullanarak bir ECG penceresini temizle."""
    if (
        isinstance(M, (bool, np.bool_))
        or not isinstance(M, (int, np.integer))
        or M < 1
    ):
        raise ValueError("M pozitif tam sayı olmalı.")

    if (
        not np.isscalar(mu)
        or not np.isfinite(mu)
        or not (0 <= mu < 2)
    ):
        raise ValueError(
            "mu sonlu olmalı ve 0 <= mu < 2 koşulunu sağlamalı."
        )

    if (
        not np.isscalar(eps)
        or not np.isfinite(eps)
        or eps <= 0
    ):
        raise ValueError("eps sonlu ve pozitif olmalı.")

    x = np.asarray(x, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)

    if x.ndim != 1 or x.size == 0 or ref.shape != x.shape:
        raise ValueError(
            "x ve ref, aynı uzunlukta ve boş olmayan 1-D diziler olmalı."
        )

    if not (np.isfinite(x).all() and np.isfinite(ref).all()):
        raise ValueError("x ve ref NaN/sonsuz değer içeremez.")

    N = len(x)
    w = np.zeros(M)
    y = np.zeros(N)
    rpad = np.concatenate([np.zeros(M - 1), ref])

    for n in range(N):
        r = rpad[n:n + M][::-1]
        v_hat = w @ r
        e = x[n] - v_hat
        w += mu * e * r / (eps + r @ r)
        y[n] = e

    y = y.astype(np.float32)

    if not np.isfinite(y).all():
        raise ValueError("NLMS sonlu olmayan çıktı üretti.")

    return y
