"""MIT-BIH ve NSTDB gerçek kayıtlarından temiz/gürültülü ECG çiftleri üretir.

Proje ana klasöründen ilk deneme:
    python -m src.make_dataset --seed 42 --out data/processed_check

Seçilen çıktı klasöründe aynı adlı dosyalar varsa üzerlerine yazılır.
Gerçek veri yüklenemezse işlem durur; otomatik sentetik geçiş yapılmaz.
"""

import hashlib
import platform
from importlib.metadata import version, PackageNotFoundError

from requests.adapters import HTTPAdapter

from requests.exceptions import (
    ChunkedEncodingError,
    ConnectionError as RequestsConnectionError,
    Timeout,)

import argparse                         # terminal argümanları
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import wfdb
except ImportError:
    wfdb = None

# Notebook'taki deney parametreleri korunuyor.
FS = 360
SEG_SEC = 10
SEG_LEN = FS * SEG_SEC
N_SEG_PER_RECORD = 20
RECORDS = ["100", "101", "103", "105", "111", "113", "117", "119", "121", "123"]
TEST_RECORDS = ["119", "121", "123"]
NOISE_TYPES = ["bw", "ma", "em"]
SNR_LEVELS = [-6, 0, 6, 12]
SNR_TOL_DB = 0.001
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


def load_mitdb_record(rec_name):
    """MIT-BIH kaydından doğrulanmış MLII sinyalini ve atım konumlarını oku."""
    rec = wfdb.rdrecord(rec_name, pn_dir="mitdb")
    ann = wfdb.rdann(rec_name, "atr", pn_dir="mitdb")

    if rec.fs != FS:
        raise ValueError(
            f"Kayıt {rec_name}: beklenen {FS} Hz, gelen {rec.fs} Hz."
        )

    signal = np.asarray(rec.p_signal)
    if (
        signal.ndim != 2
        or signal.shape[0] == 0
        or signal.shape[1] < 1
    ):
        raise ValueError(f"Kayıt {rec_name}: geçerli ilk kanal yok.")

    if not rec.sig_name or str(rec.sig_name[0]).strip() != "MLII":
        raise ValueError(f"Kayıt {rec_name}: ilk kanal MLII değil: {rec.sig_name}")

    if not rec.units or str(rec.units[0]).strip() != "mV":
        raise ValueError(f"Kayıt {rec_name}: ilk kanalın birimi mV değil: {rec.units}")

    sig = signal[:, 0].astype(np.float32)
    if not np.isfinite(sig).all():
        raise ValueError(f"Kayıt {rec_name}: ECG içinde NaN/sonsuz değer var.")
    rpeaks = np.array([
        s for s, sym in zip(ann.sample, ann.symbol)
        if sym in BEAT_SYMBOLS], dtype=np.int64)
    return sig, rpeaks

def load_nstdb_noise(name):
    """NSTDB kaydının iki kanallı gürültü sinyalini beklenen örnekleme hızında oku."""
    rec = wfdb.rdrecord(name, pn_dir="nstdb")
    if rec.fs != FS:
        raise ValueError(f"Gürültü {name}: beklenen {FS} Hz, gelen {rec.fs} Hz.")
    return rec.p_signal.astype(np.float32)


def power(x):
    """Örnek karelerinin ortalamasını float64 olarak hesapla."""
    return np.mean(x.astype(np.float64) ** 2)


def snr_db(clean, noisy):
    """Temiz hedef ile temiz hedefe göre hata sinyalinin güç oranını dB olarak hesapla."""
    c = np.asarray(clean, dtype=np.float64)
    y = np.asarray(noisy, dtype=np.float64)
    if c.ndim != 1 or c.size == 0 or y.shape != c.shape:
        raise ValueError("SNR için aynı uzunlukta, boş olmayan 1-D diziler gerekli.")
    if not (np.isfinite(c).all() and np.isfinite(y).all()):
        raise ValueError("SNR girdileri NaN/sonsuz değer içeremez.")
    pc, pe = power(c), power(y - c)
    if pc <= 0:
        raise ValueError("SNR referansının gücü pozitif olmalı.")
    return float(np.inf if pe == 0 else 10 * np.log10(pc / pe))


def add_noise(clean, noise, target_snr_db):
    """Hedef SNR için gürültüyü ölçekle, gürültülü sinyali ve ölçek katsayısını döndür."""
    clean, noise = np.asarray(clean), np.asarray(noise)
    if (clean.ndim != 1
        or clean.size == 0
        or noise.shape != clean.shape):
        raise ValueError("ECG ve gürültü aynı uzunlukta, boş olmayan 1-D diziler olmalı.")
    if (not np.isscalar(target_snr_db)
        or not np.isfinite(target_snr_db)):
        raise ValueError("Hedef SNR sonlu bir sayı olmalı.")
    clean_power, noise_power = power(clean), power(noise)
    if not (np.isfinite(clean_power) and np.isfinite(noise_power)):
        raise ValueError("Sinyal veya gürültü gücü sonlu değil.")
    if clean_power <= 0 or noise_power <= 0:
        raise ValueError("Sinyal ve gürültü güçleri pozitif olmalı.")
    alpha = np.sqrt(clean_power / (noise_power * 10 ** (target_snr_db / 10)))
    noisy = (clean + alpha * noise).astype(np.float32)
    # Kontrolü gerçekten kaydedilecek float32 çıktı üzerinde yap.
    measured = snr_db(clean, noisy)
    if (not np.isfinite(measured)
        or abs(measured - target_snr_db) > SNR_TOL_DB):
        raise ValueError(f"Hedef SNR={target_snr_db}; ölçülen SNR={measured} dB." )
    return noisy, alpha


def sha256_file(path):
    """Dosya içeriğinin SHA-256 özetini hesapla."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_with_retry(loader, name, attempts=5):
    """Geçici bağlantı hatalarında WFDB kayıt okumasını yeniden dene."""
    from wfdb.io._url import NetFileError

    retryable_statuses = {408, 429, 500, 502, 503, 504}

    for attempt in range(1, attempts + 1):
        try:
            return loader(name)

        except (
            ChunkedEncodingError,
            RequestsConnectionError,
            Timeout,
            NetFileError,
        ) as exc:
            # Yalnızca geçici olabilecek HTTP hatalarını yeniden dene.
            if isinstance(exc, NetFileError):
                if exc.status_code not in retryable_statuses:
                    raise

            if attempt == attempts:
                raise

            delay = 3 * attempt
            print(
                f"{name}: {type(exc).__name__}; "
                f"{delay} sn sonra yeniden deneniyor "
                f"({attempt + 1}/{attempts}).",
                flush=True,
            )
            time.sleep(delay)


class TimeoutHTTPAdapter(HTTPAdapter):
    """WFDB'nin HTTP çağrılarında bağlantı ve yanıt zaman aşımı uygula."""

    def send(self, request, **kwargs):
        if kwargs.get("timeout") is None:
            # Bağlantı kurma: 10 sn; veri bekleme: 30 sn.
            kwargs["timeout"] = (10, 30)
        return super().send(request, **kwargs)


def configure_wfdb_network():
    """WFDB'nin kalıcı HTTP oturumuna zaman aşımı olan bağdaştırıcıyı tak."""
    from wfdb.io import _url

    session = _url._get_session()

    for protocol in ("http://", "https://"):
        session.mount(
            protocol,
            TimeoutHTTPAdapter(
                pool_maxsize=2,
                pool_block=False,
            ),
        )


def main(seed, out_dir):
    """Kaynak kayıtları indirip verilen seed ile doğrulanmış veri kümesini üret."""
    if wfdb is None:
        raise RuntimeError(
            "wfdb kurulu değil. Scripti çalıştıran Python ortamına wfdb kur."
        )
    configure_wfdb_network()
    clean_records, rpeak_records, noise_records = {}, {}, {}
   
    t0 = time.time()
    print("Gerçek veri yükleniyor: MIT-BIH + NSTDB")
    try:
        for r in RECORDS:
            clean_records[r], rpeak_records[r] = load_with_retry(
            load_mitdb_record, r)
            print(f"kayıt {r}: {len(clean_records[r])} örnek, {len(rpeak_records[r])} atım")
        for n in NOISE_TYPES:
            noise_records[n] = load_with_retry(load_nstdb_noise, n)
            print(f"gürültü {n}: {noise_records[n].shape}")
    except Exception as e:
        # eksik/sentetik verilerle devam etmek yerine dur.
        raise RuntimeError("Gerçek veri yüklenemedi; veri üretimi durduruldu.") from e
    print(f"yükleme {time.time() - t0:.1f} sn sürdü")

    clean_segs, seg_meta, seg_rpeaks = [], [], []
    for r in RECORDS:
        sig, rp = clean_records[r], rpeak_records[r]
        for k in range(N_SEG_PER_RECORD):
            a, b = k * SEG_LEN, (k + 1) * SEG_LEN
            if b > len(sig):
                break
            seg = sig[a:b]
            seg = seg - np.mean(seg)
            clean_segs.append(seg.astype(np.float32))
            seg_rpeaks.append((rp[(rp >= a) & (rp < b)] - a).tolist())
            seg_meta.append({
                "clean_idx": len(clean_segs) - 1, "record": r, "seg_idx": k,
                "split": "test" if r in TEST_RECORDS else "train",
            })

    clean = np.stack(clean_segs)
    if clean.shape != (len(RECORDS) * N_SEG_PER_RECORD, SEG_LEN):
        raise ValueError(f"Beklenen temiz segment sayısına ulaşılamadı: {clean.shape}")
    if not np.isfinite(clean).all():
        raise ValueError("Temiz segmentlerde NaN veya sonsuz değer var.")
    print("temiz segment matrisi:", clean.shape, clean.dtype)
    print(pd.DataFrame(seg_meta)["split"].value_counts())

    # komuttan gelen seed kullanılır.
    rng = np.random.default_rng(seed)
    noisy_list, ref_list, rows = [], [], []
    for m in seg_meta:
        c = clean[m["clean_idx"]]
        for n in NOISE_TYPES:
            nrec = noise_records[n]
            if nrec.ndim != 2 or nrec.shape[1] != 2:
                raise ValueError(f"Gürültü {n}: iki kanal bekleniyor, gelen {nrec.shape}.")
            
            max_start = len(nrec) - SEG_LEN
            if max_start <= 0:
                raise ValueError(f"Gürültü {n}: kayıt yeterince uzun değil.")
            for s in SNR_LEVELS:
    # Aynı seçimi üretmek için notebook'un üst sınırı korunur.
                start = int(rng.integers(0, max_start))
                
                nz = nrec[start:start + SEG_LEN, 0]
                ref = nrec[start:start + SEG_LEN, 1]
                nz, ref = nz - nz.mean(), ref - ref.mean()
                y, alpha = add_noise(c, nz, s)
                noisy_list.append(y)
                ref_list.append((alpha * ref).astype(np.float32))
                rows.append({
                    **m, "pair_id": len(rows), "noise_type": n, "snr_db": s,
                    "noise_start": start,
                    "snr_measured": float(snr_db(c, y)),
                })

    noisy = np.stack(noisy_list)
    noise_ref = np.stack(ref_list)
    manifest = pd.DataFrame(rows)[[
        "pair_id", "clean_idx", "record", "seg_idx", "split",
        "noise_type", "snr_db", "snr_measured", "noise_start",
    ]]
    if not (np.isfinite(noisy).all() and np.isfinite(noise_ref).all()):
        raise ValueError("Üretilen çiftlerde NaN veya sonsuz değer var.")

    # bütün dosyalar komuttan gelen out_dir içine yazılır.
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "clean.npy", clean)
    np.save(out_dir / "noisy.npy", noisy)
    np.save(out_dir / "noise_ref.npy", noise_ref)
    with (out_dir / "rpeaks.json").open("w", encoding="utf-8") as f:
        json.dump(seg_rpeaks, f)
        
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    
    files = [
        "clean.npy", "noisy.npy", "noise_ref.npy",
        "rpeaks.json", "manifest.csv",
    ]
    file_hashes = {
        name: sha256_file(out_dir / name)
        for name in files
    }

    versions = {}
    for package in (
        "numpy", "pandas", "scipy",
        "wfdb", "PyWavelets", "neurokit2",
    ):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None

    metadata = {
        # Mevcut notebook'ların beklediği anahtarlar korunuyor.
        "fs": FS,
        "seg_len": SEG_LEN,
        "seed": seed,
        "synthetic": False,
        "records": RECORDS,
        "test_records": TEST_RECORDS,
        "noise_types": NOISE_TYPES,
        "snr_levels": SNR_LEVELS,

        "protocol_version": "e01-e07-v1",
        "seg_sec": SEG_SEC,
        "n_seg_per_record": N_SEG_PER_RECORD,
        "clean_count": len(clean),
        "pair_count": len(manifest),

        "ecg_channel": {
            "index": 0,
            "name": "MLII",
            "unit": "mV",
            "validated": True,
        },
        "noise_channel": 0,
        "reference_channel": 1,
        "reference_scaling": "same_alpha_as_added_noise",
        "centering": (
            "per_window_mean_removed_from_clean_and_both_noise_channels"
        ),
        "noise_window_policy": "independent_draw_per_pair_and_snr",
        "last_noise_start_inclusive": False,

        "rng": type(rng.bit_generator).__name__,
        "snr_tolerance_db": SNR_TOL_DB,
        "python_version": platform.python_version(),
        "packages": versions,

        "generator_sha256": sha256_file(Path(__file__)),
        "file_sha256": file_hashes,
        "dataset_id": hashlib.sha256(
            json.dumps(file_hashes, sort_keys=True).encode("utf-8")
        ).hexdigest(),
    }

    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(
            metadata, f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )

    print("noisy:", noisy.shape, " noise_ref:", noise_ref.shape)
    print("toplam", len(manifest), "çift kaydedildi ->", out_dir.resolve())
    print(manifest["split"].value_counts())
    print("maksimum SNR farkı:", (manifest.snr_db - manifest.snr_measured).abs().max())
    print(manifest.head().to_string(index=False))


def cli(argv=None):
    """Varsayılan olarak ayrı bir aday veri paketi üret."""
    data = Path(__file__).resolve().parents[1] / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=data / "processed_candidate")
    parser.add_argument("--replace-published", action="store_true",
                        help="Açıkça seçilen data/processed paketinin üzerine yazmaya izin ver.")
    args = parser.parse_args(argv)
    if args.out.resolve() == (data / "processed").resolve() and not args.replace_published:
        parser.error("data/processed için --replace-published gerekir. Aday paket için --out seçeneğini kaldırın.")
    main(args.seed, args.out)


if __name__ == "__main__":
    cli()
