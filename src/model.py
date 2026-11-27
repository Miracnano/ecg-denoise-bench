"""Eğitilmiş notebook ConvDAE modeli ve tek segment çıkarım arayüzü.

Bu modül eğitim başlatmaz. Mimari ve normalizasyon 02_modelleme.ipynb ile
aynıdır; yalnızca gürültülü girişin ortalama/std değerlerini kullanır.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn


class ConvDAE(nn.Module):
    """Tek kanallı ECG penceresini temizleyen 1D evrişimli autoencoder."""

    def __init__(self, k=15):
        super().__init__()
        p = k // 2
        self.enc = nn.Sequential(
            nn.Conv1d(1, 16, k, padding=p), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, k, padding=p), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, k, padding=p), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv1d(32, 16, k, padding=p), nn.ReLU(),
            nn.Upsample(scale_factor=2), nn.Conv1d(16, 1, k, padding=p),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def normalize(x):
    """Eğitimdeki float32 giriş normalizasyonunu aynen uygula."""
    mu, sd = x.mean(), x.std() + 1e-8
    return (x - mu) / sd, mu, sd


class DAEDenoiser:
    """CPU ağırlıklarını bir kez yükle; çağrılarda aynı modeli kullan."""

    def __init__(self, checkpoint, *, fs=360, seg_len=3600, kernel_size=15):
        self.fs, self.seg_len = fs, seg_len
        self.model = ConvDAE(k=kernel_size)
        state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    def __call__(self, x, fs):
        """(N,) gürültülü float32 segment -> aynı uzunlukta float32 çıktı."""
        x = np.asarray(x, dtype=np.float32)
        if fs != self.fs or x.shape != (self.seg_len,):
            raise ValueError("DAE girdisinin fs/uzunluğu eğitim protokolüyle uyuşmuyor.")
        if not np.isfinite(x).all():
            raise ValueError("DAE girdisi NaN/inf içeremez.")
        xn, mu, sd = normalize(x)
        with torch.inference_mode():
            y = self.model(torch.tensor(xn, dtype=torch.float32).view(1, 1, -1))
        y = (y.numpy().ravel() * sd + mu).astype(np.float32)
        if y.shape != x.shape or not np.isfinite(y).all():
            raise ValueError("DAE geçersiz çıktı üretti.")
        return y
