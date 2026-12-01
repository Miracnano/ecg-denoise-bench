"""Hafta 3/6: üç R tepesi dedektörünü aynı gürültülü test çiftlerinde karşılaştır.

Proje kökünden: python -B -m src.compare_detectors
Notebook aynı run_detector_comparison işlevini çağırır. Girdi noisy.npy'dir;
ek ecg_clean ön işlemi, artefakt düzeltmesi veya tepe kaydırması uygulanmaz.
±50 ms tolerans ve kenar kırpma genişliği birbirinden bağımsızdır.
"""

import argparse
import json
import platform
import tempfile
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import neurokit2 as nk
import numpy as np
import pandas as pd
import scipy

from .benchmark import ROOT, DATA_FILES, file_hash, load_dataset, publish_output
from .metrics import rpeak_metrics, sensitivity, ppv

DETECTORS = ("neurokit", "pantompkins1985", "hamilton2002")
COLORS = {"neurokit": "#0072B2", "pantompkins1985": "#D55E00", "hamilton2002": "#009E73"}


def aggregate_counts(pairs, keys):
    """Oranların ortalaması yerine önce atım sayımlarını topla."""
    if "run_id" in pairs and (pairs.run_id.isna().any() or pairs.run_id.nunique() != 1):
        raise ValueError("Farklı koşuların sonuçları birleştirilemez.")
    table = pairs.groupby(keys, sort=False).agg(
        pair_count=("pair_id", "size"), tp=("tp", "sum"), fp=("fp", "sum"),
        fn=("fn", "sum"), mean_time_ms=("time_ms", "mean"),
        warning_count=("warning_count", "sum"),
    ).reset_index()
    table["sensitivity"] = [sensitivity(int(r.tp), int(r.fn)) for r in table.itertuples()]
    table["ppv"] = [ppv(int(r.tp), int(r.fp)) for r in table.itertuples()]
    table["sensitivity_defined"] = (table.tp + table.fn) > 0
    table["ppv_defined"] = (table.tp + table.fp) > 0
    if "run_id" in pairs:
        table.insert(0, "run_id", pairs.run_id.iloc[0])
    return table


def validate_pairs(pairs, test, fs, edge_margin, run_id):
    """Eksik, yinelenen veya farklı koşuya ait sonuçları kaydetmeden reddet."""
    if len(pairs) != len(test) * len(DETECTORS) or set(pairs.detector) != set(DETECTORS):
        raise ValueError("Üç dedektörün test kapsamı eksik.")
    if pairs.duplicated(["detector", "pair_id"]).any():
        raise ValueError("Yinelenen dedektör/çift sonucu var.")
    if not pairs.run_id.eq(run_id).all():
        raise ValueError("Sonuçlar aynı koşuya ait değil.")
    if not pairs.split.eq("test").all():
        raise ValueError("Karşılaştırma test dışı sonuç içeriyor.")
    for column in ("tp", "fp", "fn"):
        if pairs[column].dtype.kind not in "iu" or (pairs[column] < 0).any():
            raise ValueError("Atım sayımları negatif olmayan tam sayı olmalı.")
    identity = ["pair_id", "clean_idx", "record", "seg_idx", "split", "noise_type", "snr_db"]
    reference = test[identity].copy()
    reference["record"] = reference.record.astype(str)
    reference = reference.sort_values("pair_id").reset_index(drop=True)
    for _, rows in pairs.groupby("detector"):
        actual = rows[identity].sort_values("pair_id").reset_index(drop=True)
        if not actual.equals(reference):
            raise ValueError("Dedektörler aynı test çiftlerini değerlendirmiyor.")
    if not pairs.tol_samples.eq(int(round(.05 * fs))).all() or not pairs.edge_margin_samples.eq(edge_margin).all():
        raise ValueError("Eşleştirme protokolü sonuçlar arasında değişmiş.")
    if not np.isfinite(pairs.time_ms).all() or (pairs.time_ms < 0).any():
        raise ValueError("Dedektör süresi geçersiz.")
    if not (pairs.tp + pairs.fn).groupby(pairs.pair_id).nunique().eq(1).all():
        raise ValueError("Dedektörler için farklı sayıda gerçek atım kullanılmış.")
    for name, other in (("sensitivity", "fn"), ("ppv", "fp")):
        denominator = pairs.tp + pairs[other]
        expected = pairs.tp / denominator.replace(0, np.nan)
        if not np.allclose(pairs[name], expected, rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError(f"Sayım ve oran uyuşmuyor: {name}")


def evaluate_detectors(test, noisy, rpeaks, fs, *, detectors=DETECTORS, edge_margin=0):
    """Her dedektör/çift için tek satır; hatalar bağlamıyla birlikte işlemi durdurur."""
    if test.empty or not test.split.eq("test").all() or test.pair_id.duplicated().any():
        raise ValueError("Tekil çiftlerden oluşan, boş olmayan test manifesti gerekli.")
    detectors = tuple(detectors)
    if not detectors or len(set(detectors)) != len(detectors) or not set(detectors) <= set(DETECTORS):
        raise ValueError("Dedektör listesi geçersiz veya yinelenmiş.")
    tol = int(round(0.05 * fs))
    # Aralık parametrelerini ilk dedektör çağrısından önce doğrula.
    rpeak_metrics([], [], tol=tol, segment_len=noisy.shape[1], edge_margin=edge_margin)
    rows = []
    for detector in detectors:
        for r in test.itertuples(index=False):
            x = np.array(noisy[r.pair_id], copy=True)
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    start = time.perf_counter()
                    _, info = nk.ecg_peaks(x, sampling_rate=fs, method=detector,
                                           correct_artifacts=False, show=False)
                    elapsed_ms = (time.perf_counter() - start) * 1000
                scores = rpeak_metrics(rpeaks[r.clean_idx], info["ECG_R_Peaks"], tol=tol,
                                       segment_len=len(x), edge_margin=edge_margin)
            except Exception as exc:
                raise RuntimeError(f"Dedektör başarısız: detector={detector}, pair_id={r.pair_id}") from exc
            rows.append({
                "detector": detector, "pair_id": r.pair_id, "clean_idx": r.clean_idx,
                "record": str(r.record), "seg_idx": r.seg_idx, "split": r.split,
                "noise_type": r.noise_type, "snr_db": r.snr_db,
                "tol_samples": tol, "edge_margin_samples": edge_margin,
                "time_ms": elapsed_ms, **scores, "warning_count": len(caught),
                "warning_messages": " | ".join(str(w.message) for w in caught),
            })
        print(f"{detector}: {len(test)} test çifti tamamlandı", flush=True)
    return pd.DataFrame(rows)


def draw_comparison(summary, noise_types, snr_levels, path):
    """Gürültü ve SNR koşullarında dedektörlerin duyarlılık ve PPV grafiklerini kaydet."""
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False,
                               "axes.spines.right": False}):
        fig = Figure(figsize=(15, 7), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, len(noise_types), sharex=True, sharey=True, squeeze=False)
        for column, noise in enumerate(noise_types):
            for row, metric in enumerate(("sensitivity", "ppv")):
                ax = axes[row, column]
                for detector in DETECTORS:
                    values = summary[(summary.detector == detector) & (summary.noise_type == noise)].sort_values("snr_db")
                    ax.plot(values.snr_db, 100 * values[metric], marker="o", markersize=4,
                            color=COLORS[detector], label=detector)
                ax.set_ylim(0, 105)
                ax.set_yticks([0, 25, 50, 75, 100])
                ax.set_xticks(snr_levels)
                ax.grid(axis="y", alpha=.2)
                if row == 0:
                    ax.set_title(noise.upper())
                else:
                    ax.set_xlabel("Giriş SNR (dB)")
        axes[0, 0].set_ylabel("Sensitivity (%)")
        axes[1, 0].set_ylabel("PPV (%)")
        axes[1, -1].legend(loc="lower right", fontsize=8)
        fig.suptitle("Ham gürültülü test ECG: R tepesi dedektörleri · tolerans ±50 ms")
        fig.savefig(path, dpi=160)
        fig.clear()


def run_detector_comparison(data_dir=ROOT / "data" / "processed", out_dir=ROOT / "results", *,
                            edge_margin=0, origin="script"):
    """Hesaplama ve kayıt için notebook/terminal ortak giriş noktası."""
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    if any(out_dir.resolve().is_relative_to(p.resolve())
           for p in (data_dir, ROOT / "data", ROOT / "src", ROOT / "tests", ROOT / "notebooks")):
        raise ValueError("Dedektör çıktıları veri veya kaynak klasörüne yazılamaz.")
    run_id = uuid4().hex
    started = datetime.now(timezone.utc).isoformat()
    print(f"Yeni dedektör koşusu: {run_id}", flush=True)
    meta, manifest, _, noisy, _, hashes = load_dataset(data_dir)
    rpeaks = json.loads((data_dir / "rpeaks.json").read_text(encoding="utf-8"))
    if len(rpeaks) != meta["clean_count"]:
        raise ValueError("Anotasyon sayısı temiz segment sayısıyla uyuşmuyor.")
    test = manifest[manifest.split == "test"].sort_values("pair_id").reset_index(drop=True)
    # Önceki detector_*.csv dosyaları okunmaz; tüm sonuçlar bu koşuda hesaplanır.
    pairs = evaluate_detectors(test, noisy, rpeaks, meta["fs"], edge_margin=edge_margin)
    pairs.insert(0, "run_id", run_id)
    validate_pairs(pairs, test, meta["fs"], edge_margin, run_id)
    summary = aggregate_counts(pairs, ["detector", "noise_type", "snr_db"])
    by_noise = aggregate_counts(pairs, ["detector", "noise_type"])
    overall = aggregate_counts(pairs, ["detector"])
    if any(file_hash(data_dir / name) != hashes[name] for name in DATA_FILES):
        raise RuntimeError("Dataset karşılaştırma sırasında değişti; sonuçlar kaydedilmedi.")
    metadata = {
        "run_id": run_id, "started_at_utc": started, "completed": True,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "origin": origin, "dataset_id": meta["dataset_id"], "dataset_file_sha256": hashes,
        "detectors": list(DETECTORS), "test_pairs": len(test), "result_rows": len(pairs),
        "test_records": sorted(test.record.astype(str).unique().tolist()),
        "input": "noisy.npy", "additional_ecg_clean": False, "correct_artifacts": False,
        "automatic_delay_correction": False, "fs": meta["fs"], "seg_len": meta["seg_len"],
        "tolerance_ms": 50, "tol_samples": int(round(.05 * meta["fs"])),
        "edge_margin_samples": edge_margin, "matching": "one_to_one_maximum_count",
        "aggregation": "sum_TP_FP_FN_then_compute_ratios", "undefined_ratio": "NaN",
        "timing_policy": "single_ecg_peaks_call_no_warmup_no_metric_time",
        "os": platform.system(), "os_release": platform.release(), "architecture": platform.machine(),
        "numpy_version": np.__version__, "scipy_version": scipy.__version__,
        "neurokit2_version": nk.__version__, "python_version": platform.python_version(),
        "source_sha256": {name: file_hash(ROOT / "src" / name)
                          for name in ("compare_detectors.py", "metrics.py", "benchmark.py")},
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".detectors-", dir=out_dir) as directory:
        stage = Path(directory).resolve()
        if stage.parent != out_dir.resolve():
            raise RuntimeError("Geçici klasör çıktı klasörünün dışında.")
        for name, frame in (("detector_pairs.csv", pairs), ("detector_summary.csv", summary),
                            ("detector_by_noise.csv", by_noise), ("detector_overall.csv", overall)):
            frame.to_csv(stage / name, index=False, na_rep="NaN")
        (stage / "figures").mkdir()
        draw_comparison(summary, meta["noise_types"], meta["snr_levels"], stage / "figures" / "detector_comparison.png")
        names = ["detector_pairs.csv", "detector_summary.csv", "detector_by_noise.csv",
                 "detector_overall.csv", "figures/detector_comparison.png"]
        metadata["output_sha256"] = {name: file_hash(stage / name) for name in names}
        for name in names[:4]:
            saved = pd.read_csv(stage / name)
            if not saved.run_id.eq(run_id).all():
                raise RuntimeError("Geçici çıktı dosyası yanlış koşuya ait.")
        (stage / "detector_meta.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in (*names, "detector_meta.json"):
            target = out_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            publish_output(stage / name, target)
    print(overall[["detector", "pair_count", "tp", "fp", "fn", "sensitivity", "ppv"]].to_string(index=False))
    print(f"Kaydedildi: {out_dir.resolve()} / detector_*.csv, detector_meta.json, figures/detector_comparison.png")
    return pairs, summary, by_noise, overall


def main(argv=None):
    """Komut satırından ham gürültülü segmentlerdeki dedektör karşılaştırmasını çalıştır."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--edge-margin", type=int, default=0)
    args = parser.parse_args(argv)
    return run_detector_comparison(args.data, args.out_dir, edge_margin=args.edge_margin)


if __name__ == "__main__":
    main()
