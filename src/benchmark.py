"""Tüm test çiftleri x seçilen yöntemler için metrik ve süre benchmark'ı.

Proje kökünden: python -B -m src.benchmark
Seçim: python -B -m src.benchmark --methods bandpass,wavelet,nlms --out results/klasik/results.csv

Varsayılan beş yöntemdir; DAE ağırlıkları eksikse sessizce atlanmaz.
Süre yalnızca tek segment yöntem çağrısıdır: veri/model yükleme, kopyalama
ve metrik hesabı hariçtir. Her yöntem için bir ölçümsüz ısınma çağrısı yapılır.
DAE'nin normalizasyonu ve tensör dönüşümü kendi yöntem süresine dahildir.
CPU/4 thread kullanılır. Ölçülen süreler koşudan koşuya değişir.
"""

import argparse
import hashlib
import json
import platform
import os
import tempfile
import time
import subprocess
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import denoise_bandpass, denoise_nk, denoise_nlms, denoise_wavelet
from .metrics import all_metrics

ROOT = Path(__file__).resolve().parents[1]
METHOD_NAMES = ("ecg_clean", "bandpass", "wavelet", "nlms", "dae")
METRICS = ("snr_in", "snr_out", "snr_imp", "rmse", "prd", "corr")
DATA_FILES = ("clean.npy", "noisy.npy", "noise_ref.npy", "rpeaks.json", "manifest.csv", "meta.json")


def file_hash(path):
    """Dosyanın SHA-256 özetini tamamını belleğe almadan hesapla."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def publish_output(source, destination):
    """Dosyayı yayımla; Windows'ta hedef klasörün erişim izinlerini miras al.

    TemporaryDirectory kısıtlı bir DACL kullanabilir. os.replace bu izinleri
    de taşıdığı için dosyayı oluşturan sandbox hesabı dışındaki kullanıcılar
    çıktıyı açamayabilir. /reset yalnızca bu çıktı dosyasını etkiler.
    """
    os.replace(source, destination)
    if os.name == "nt":
        subprocess.run(["icacls", str(Path(destination).resolve()), "/reset", "/Q"],
                       check=True, capture_output=True, text=True)


def parse_methods(text):
    """Virgülle ayrılan yöntem adlarının desteklendiğini ve tekil olduğunu doğrula."""
    names = [name.strip() for name in text.split(",")]
    if (not names or any(name not in METHOD_NAMES for name in names)
            or len(set(names)) != len(names)):
        raise argparse.ArgumentTypeError(
            "Yöntemler tekrar etmeden virgülle ayrılmalı: " + ",".join(METHOD_NAMES)
        )
    return names


def load_dataset(directory):
    """Mevcut veriyi salt okunur yükle; özetleri ve eşleşmeleri doğrula."""
    directory = Path(directory)
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
    hashes = {name: file_hash(directory / name) for name in DATA_FILES}
    if meta.get("synthetic") is not False:
        raise ValueError("Benchmark gerçek MIT-BIH/NSTDB verisi gerektirir.")
    expected = meta["file_sha256"]
    if set(expected) != set(DATA_FILES) - {"meta.json"}:
        raise ValueError("Dataset dosya özeti listesi eksik veya beklenmedik.")
    if any(hashes[name] != digest for name, digest in expected.items()):
        raise ValueError("Dataset dosyaları metadata SHA-256 özetleriyle eşleşmiyor.")
    dataset_id = hashlib.sha256(json.dumps(expected, sort_keys=True).encode("utf-8")).hexdigest()
    if meta["dataset_id"] != dataset_id:
        raise ValueError("dataset_id tutarsız.")
    clean, noisy, ref = (
        np.load(directory / name, mmap_mode="r", allow_pickle=False)
        for name in ("clean.npy", "noisy.npy", "noise_ref.npy")
    )
    mf = pd.read_csv(directory / "manifest.csv", dtype={"record": str})
    if (clean.shape != (meta["clean_count"], meta["seg_len"])
            or noisy.shape != (meta["pair_count"], meta["seg_len"])
            or ref.shape != noisy.shape or len(mf) != len(noisy)):
        raise ValueError("Dataset boyutları metadata ile uyuşmuyor.")
    if any(a.dtype != np.float32 or not np.isfinite(a).all() for a in (clean, noisy, ref)):
        raise ValueError("Dataset sonlu float32 sinyaller içermeli.")
    for column in ("pair_id", "clean_idx", "seg_idx"):
        if (mf[column].dtype.kind not in "iu" or mf[column].isna().any()
                or (mf[column] < 0).any()):
            raise ValueError(f"Geçersiz manifest indeksi: {column}")
    if not np.array_equal(mf.pair_id, np.arange(len(noisy))):
        raise ValueError("pair_id satırları dizi indeksleriyle eşleşmiyor.")
    if not mf.clean_idx.between(0, len(clean) - 1).all():
        raise ValueError("clean_idx dizi sınırları dışında.")
    if not mf.split.isin(["train", "test"]).all():
        raise ValueError("Manifest train/test dışında split içeriyor.")
    if not mf.groupby("clean_idx")[["record", "seg_idx", "split"]].nunique().eq(1).all().all():
        raise ValueError("Aynı temiz segmentin kayıt/segment/split bilgileri tutarsız.")
    if mf[["record", "seg_idx", "noise_type", "snr_db"]].duplicated().any():
        raise ValueError("Manifest yinelenen çift koşulları içeriyor.")
    expected_combinations = {(n, s) for n in meta["noise_types"] for s in meta["snr_levels"]}
    for _, group in mf.groupby("clean_idx"):
        if set(zip(group.noise_type, group.snr_db)) != expected_combinations:
            raise ValueError("Temiz segmentin gürültü/SNR kombinasyonları eksik.")
    train_records = set(mf.loc[mf.split == "train", "record"])
    test_records = set(mf.loc[mf.split == "test", "record"])
    if (train_records & test_records or test_records != set(map(str, meta["test_records"]))
            or train_records | test_records != set(map(str, meta["records"]))):
        raise ValueError("Kayıt bazlı train/test ayrımı metadata ile uyuşmuyor.")
    if not train_records or not test_records:
        raise ValueError("Train ve test kayıtları boş olamaz.")
    return meta, mf, clean, noisy, ref, hashes


def build_methods(names, meta, hashes, checkpoint, training_meta_path):
    """Notebook varsayılanlarını koru; DAE varsa dataset/checkpoint bağını doğrula."""
    available = {
        "ecg_clean": lambda x, fs, ref: denoise_nk(x, fs),
        "bandpass": lambda x, fs, ref: denoise_bandpass(x, fs),
        "wavelet": lambda x, fs, ref: denoise_wavelet(x, fs),
        "nlms": lambda x, fs, ref: denoise_nlms(x, fs, ref=ref),
    }
    training = None
    if "dae" in names:
        from .model import DAEDenoiser
        training = json.loads(Path(training_meta_path).read_text(encoding="utf-8"))
        if (training["dataset_file_sha256"] != hashes
                or training["dataset_id"] != meta["dataset_id"]
                or training["checkpoint_sha256"] != file_hash(checkpoint)
                or training["fs"] != meta["fs"] or training["seg_len"] != meta["seg_len"]
                or training["model"] != "ConvDAE"
                or training["normalization"] != "per_noisy_window_mean_and_std_plus_1e-8_shared_with_target"
                or set(map(str, training["train_records"])) & set(map(str, meta["test_records"]))):
            raise ValueError(
                "DAE eğitim metadata'sı veri/model protokolüyle eşleşmiyor. "
                "Hazır modeli arşivdeki data/processed ile kullanın. Yeni paket için o paketle "
                "eğitilmiş modeli --checkpoint ve --training-meta ile seçin."
            )
        dae = DAEDenoiser(checkpoint, fs=meta["fs"], seg_len=meta["seg_len"],
                          kernel_size=training["kernel_size"])
        available["dae"] = lambda x, fs, ref: dae(x, fs)
    return {name: available[name] for name in names}, training


def evaluate_pairs(test, clean, noisy, ref, fs, methods, *, warmup=True, return_outputs=False):
    """Satırları hesapla; istenirse R tepesi analizi için çıktıları da döndür."""
    if test.empty or not test.split.eq("test").all():
        raise ValueError("Değerlendirme yalnızca boş olmayan test split'i alır.")
    rows, outputs = [], {}
    for name, fn in methods.items():
        if return_outputs:
            outputs[name] = np.empty((len(test), noisy.shape[1]), dtype=np.float32)
        if warmup:
            first = test.iloc[0]
            fn(np.array(noisy[first.pair_id], copy=True), fs,
               np.array(ref[first.pair_id], copy=True))
        for index, r in enumerate(test.itertuples(index=False)):
            # Kopya oluşturma ölçüm dışında; yöntem dataset'i değiştiremez.
            x = np.array(noisy[r.pair_id], copy=True)
            reference = np.array(ref[r.pair_id], copy=True)
            try:
                start = time.perf_counter()
                y = fn(x, fs, reference)
                elapsed_ms = (time.perf_counter() - start) * 1000
                if (not isinstance(y, np.ndarray) or y.shape != x.shape
                        or y.dtype != np.float32 or not np.isfinite(y).all()):
                    raise ValueError("Yöntem aynı uzunlukta sonlu float32 çıktı vermeli.")
                metrics = all_metrics(clean[r.clean_idx], noisy[r.pair_id], y)
                if return_outputs:
                    outputs[name][index] = y
            except Exception as exc:
                raise RuntimeError(f"Benchmark başarısız: method={name}, pair_id={r.pair_id}") from exc
            rows.append({
                "method": name, "pair_id": r.pair_id, "clean_idx": r.clean_idx,
                "record": r.record, "seg_idx": r.seg_idx, "split": r.split,
                "noise_type": r.noise_type, "snr_db": r.snr_db,
                "time_ms": elapsed_ms, **metrics,
            })
        print(f"{name}: {len(test)} test çifti tamamlandı", flush=True)
    results = pd.DataFrame(rows)
    return (results, outputs) if return_outputs else results


def archive_metric_matches(method, metric, measured, archived):
    """Arşivdeki dalga şekli metriklerini skaler veya dizi olarak karşılaştır."""
    rtol, atol = 1e-7, 1e-7
    if method == "dae":
        if metric in ("snr_out", "snr_imp"):
            rtol, atol = 0.0, 2e-6  # dB; float32 CPU çıkarımındaki fark
        elif metric == "prd":
            rtol = 2.5e-7  # 2e-6 dB için bağıl hata yaklaşık 2.3e-7
    return np.isclose(measured, archived, rtol=rtol, atol=atol, equal_nan=False)


def metric_validity(results):
    """NaN/inf değerleri ortalamalarda görünmez hale gelmeden say."""
    rows = []
    for keys, group in results.groupby(["method", "noise_type", "snr_db"], sort=False):
        for metric in (*METRICS, "time_ms"):
            a = group[metric].to_numpy(dtype=np.float64)
            rows.append(dict(zip(("method", "noise_type", "snr_db"), keys),
                             metric=metric, total_count=len(a),
                             finite_count=int(np.isfinite(a).sum()),
                             nan_count=int(np.isnan(a).sum()),
                             posinf_count=int(np.isposinf(a).sum()),
                             neginf_count=int(np.isneginf(a).sum())))
    return pd.DataFrame(rows)


def output_paths(out, data_dir, checkpoint, training_meta_path, *, methods=METHOD_NAMES):
    """Sonuç CSV'si ve bağlı çıktıların hedeflerini kayıttan önce doğrula."""
    out = Path(out)
    if out.suffix.lower() != ".csv":
        raise ValueError("Benchmark sonuç dosyasının uzantısı .csv olmalı.")

    destinations = [out, out.parent / "timing_summary.csv",
                    out.parent / "metric_validity.csv", out.parent / "summary_method_noise_snr.csv",
                    out.parent / "figures" / "boxplot_method_noise.png",
                    out.parent / "figures" / "line_method_snr.png", out.parent / "benchmark_meta.json"]
    root = ROOT.resolve()
    if out.resolve() == (root / "results/results.csv").resolve() and set(methods) != set(METHOD_NAMES):
        raise ValueError("Kısmi benchmark için ayrı bir hedef seçin: --out results/deneme/results.csv")
    run_dir = out.parent.resolve()
    results_dir = (root / "results").resolve()
    protected_dirs = (root / "src", root / "tests", root / "notebooks", root / "data", Path(data_dir))
    protected_dirs = tuple(folder.resolve() for folder in protected_dirs)
    model_files = (Path(checkpoint).resolve(), Path(training_meta_path).resolve())
    if run_dir.is_relative_to(results_dir):
        if out.name != "results.csv" or any(
            run_dir.is_relative_to(results_dir / folder) for folder in ("figures", "reports")
        ):
            raise ValueError("Depoda her koşu kendi klasöründeki results.csv dosyasına yazılmalı.")
    elif out.name.lower() in {
        "rpeak_pairs.csv", "rpeak_results.csv", "detector_pairs.csv", "detector_summary.csv",
        "detector_by_noise.csv", "detector_overall.csv", "dae_training_history.csv",
        "noise_psd_diagnostics.csv", "noise_type_comparison.csv",
    }:
        raise ValueError("Bu CSV adı başka bir analizin çıktısı için ayrılmış.")

    targets = [destination.resolve() for destination in destinations]
    if any(target != run_dir / dest.relative_to(out.parent)
           for dest, target in zip(destinations, targets)):
        raise ValueError("Benchmark dosyaları başka bir konuma yönlendirilemez.")
    for target in targets:
        if target.is_relative_to(root) and not target.is_relative_to(results_dir):
            raise ValueError("Depo içindeki benchmark çıktıları results/ altında olmalı.")
        if target in model_files or any(target.is_relative_to(folder) for folder in protected_dirs):
            raise ValueError("Benchmark çıktısı veri, kaynak veya model üzerine yazamaz.")
    if len(set(targets)) != len(targets):
        raise ValueError("Çıktı dosyaları aynı ada sahip olamaz.")
    return destinations


def canonical_results(results, manifest):
    """Eski notebook satırlarını da manifest ile doğrulanmış ortak şemaya taşı."""
    required = {"method", "pair_id", "record", "seg_idx", "noise_type", "snr_db", "time_ms", *METRICS}
    if not required <= set(results.columns) or results.empty:
        raise ValueError("Sonuç tablosunun zorunlu sütunları eksik veya tablo boş.")
    results = results.copy()
    results["record"] = results.record.astype(str)
    manifest = manifest.copy()
    manifest["record"] = manifest.record.astype(str)
    test = manifest.loc[manifest.split == "test"].set_index("pair_id")
    if results.pair_id.dtype.kind not in "iu" or not results.pair_id.isin(test.index).all():
        raise ValueError("Sonuç tablosu test dışında veya geçersiz pair_id içeriyor.")
    for column in ("record", "seg_idx", "noise_type", "snr_db", "clean_idx", "split"):
        expected = test.loc[results.pair_id, column].to_numpy()
        if column not in results:
            results[column] = expected
        elif not np.array_equal(results[column].to_numpy(), expected):
            raise ValueError(f"Sonuç/manifest eşleşmesi hatalı: {column}")
    if results.duplicated(["method", "pair_id"]).any():
        raise ValueError("Yinelenen yöntem/çift sonucu var.")
    for _, group in results.groupby("method"):
        if set(group.pair_id) != set(test.index):
            raise ValueError("Her yöntem tüm test çiftlerini içermeli.")
    if not np.isfinite(results.time_ms).all() or (results.time_ms < 0).any():
        raise ValueError("Süreler sonlu ve negatif olmayan değerler olmalı.")
    columns = ["method", "pair_id", "clean_idx", "record", "seg_idx", "split",
               "noise_type", "snr_db", "time_ms", *METRICS]
    return results[columns]


def save_benchmark_results(results, *, out, data_dir, meta, manifest, hashes,
                           training=None, checkpoint=ROOT / "results" / "dae.pt",
                           training_meta_path=ROOT / "results" / "dae_training_meta.json",
                           origin="script",
                           timing_policy="one_untimed_warmup_then_single_segment_call_perf_counter"):
    """Notebook ve CLI için tek kayıt kapısı; bağlı özet/figürleri de yenile."""
    out, data_dir = Path(out), Path(data_dir)
    results = canonical_results(results, manifest)
    names = results.method.drop_duplicates().tolist()
    destinations = output_paths(out, data_dir, checkpoint, training_meta_path, methods=names)
    test = manifest.loc[manifest.split == "test"]
    if hashes != {name: file_hash(data_dir / name) for name in DATA_FILES}:
        raise RuntimeError("Dataset değişti; sonuçlar kaydedilmedi.")
    if "dae" in names:
        if (training is None or file_hash(checkpoint) != training["checkpoint_sha256"]
                or training["dataset_file_sha256"] != hashes):
            raise ValueError("Kaydedilecek sonuçlar DAE/veri metadata'sıyla eşleşmiyor.")
    timing = results.groupby("method", sort=False).agg(
        pair_count=("pair_id", "size"), mean_time_ms=("time_ms", "mean"),
        median_time_ms=("time_ms", "median"), total_time_ms=("time_ms", "sum"),
    ).reset_index()
    audit = metric_validity(results)
    run_meta = {
        "dataset_id": meta["dataset_id"], "dataset_file_sha256": hashes,
        "methods": names, "test_pairs": len(test), "result_rows": len(results),
        "test_records": sorted(test.record.astype(str).unique().tolist()),
        "data_directory": str(data_dir.resolve()), "origin": origin,
        "fs": meta["fs"], "seg_len": meta["seg_len"], "seed": meta["seed"],
        "device": "cpu", "torch_threads": 4 if training else None,
        "timing_policy": timing_policy,
        "timing_excludes": ["data/model_loading", "input_copy", "metrics"],
        "nonfinite_policy": "preserve_raw_NaN_inf_and_report_counts_in_metric_validity.csv",
        "nlms_reference": "NSTDB_channel_1_scaled_by_same_alpha_as_added_channel_0",
        "parameters": {"ecg_clean": {"method": "neurokit"},
                       "bandpass": {"low": 0.5, "high": 40.0, "order": 4},
                       "wavelet": {"wavelet": "sym8", "requested_level": 8,
                                   "effective_level": 7, "remove_baseline": True, "mode": "soft"},
                       "nlms": {"mu": 0.05, "M": 32, "eps": 1e-6}},
        "checkpoint_sha256": training["checkpoint_sha256"] if training else None,
        "python_version": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "neurokit2", "PyWavelets")},
        "source_sha256": {name: file_hash(ROOT / "src" / name)
                          for name in ("benchmark.py", "model.py", "baselines.py", "metrics.py", "summarize.py")},
        "source_hash_role": "exporter_and_current_method_sources",
    }
    if training:
        run_meta["packages"]["torch"] = version("torch")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Bütün dosyaları önce hazırla: rapor hatasında eski koşuyu yarım güncelleme.
    from .summarize import summarize_results
    with tempfile.TemporaryDirectory(prefix=".benchmark-", dir=out.parent) as directory:
        stage = Path(directory).resolve()
        if stage.parent != out.parent.resolve():
            raise RuntimeError("Geçici kayıt klasörü çıktı klasörünün dışında.")
        staged_result = stage / out.name
        results.to_csv(staged_result, index=False, na_rep="NaN")
        timing.to_csv(stage / "timing_summary.csv", index=False)
        audit.to_csv(stage / "metric_validity.csv", index=False)
        run_meta["results_sha256"] = file_hash(staged_result)
        (stage / "benchmark_meta.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        # Aynı SHA kontrolü hem CLI hem notebook kaydında çalışır.
        summarize_results(staged_result, stage, verbose=False)
        for destination in destinations:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # Metadata en son değiştirilir; kesintide SHA kontrolü uyumsuzluğu yakalar.
            publish_output(stage / destination.relative_to(out.parent), destination)
    print(timing.to_string(index=False), flush=True)
    print(f"Kaydedildi: {out.resolve()}", flush=True)
    return results


def run_benchmark(data_dir=ROOT / "data" / "processed", out=ROOT / "results" / "results.csv",
                  names=METHOD_NAMES, checkpoint=ROOT / "results" / "dae.pt",
                  training_meta_path=ROOT / "results" / "dae_training_meta.json", *,
                  keep_outputs=False, origin="script"):
    """Ortak hesaplama/kayıt akışı; (sonuçlar, sinyal çıktıları, test manifesti)."""
    names = parse_methods(",".join(names))
    data_dir = Path(data_dir)
    output_paths(out, data_dir, checkpoint, training_meta_path, methods=names)
    meta, mf, clean, noisy, ref, hashes = load_dataset(data_dir)
    if "dae" in names:
        import torch
        torch.set_num_threads(4)
        torch.use_deterministic_algorithms(True)
    methods, training = build_methods(names, meta, hashes, checkpoint, training_meta_path)
    test = mf.loc[mf.split == "test"].sort_values("pair_id").reset_index(drop=True)
    print(f"Dataset: {meta['dataset_id']}; {len(test)} test çifti x {len(methods)} yöntem", flush=True)
    evaluated = evaluate_pairs(test, clean, noisy, ref, meta["fs"], methods, return_outputs=keep_outputs)
    results, outputs = evaluated if keep_outputs else (evaluated, {})
    results = save_benchmark_results(
        results, out=out, data_dir=data_dir, meta=meta, manifest=mf, hashes=hashes,
        training=training, checkpoint=checkpoint, training_meta_path=training_meta_path, origin=origin,
    )
    return results, outputs, test


def main(argv=None):
    """Komut satırı seçeneklerini okuyup benchmark sonuçlarını üret."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "results.csv",
                        help="Sonuç CSV dosyası. Depoda results/results.csv veya ayrı bir koşu klasöründe results.csv kullanın.")
    parser.add_argument("--methods", type=parse_methods, default=list(METHOD_NAMES),
                        help="Yöntem alt kümesi için ayrı bir --out klasörü gerekir.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "results" / "dae.pt")
    parser.add_argument("--training-meta", type=Path, default=ROOT / "results" / "dae_training_meta.json")
    args = parser.parse_args(argv)
    results, _, _ = run_benchmark(args.data, args.out, args.methods, args.checkpoint, args.training_meta)
    return results


if __name__ == "__main__":
    main()
