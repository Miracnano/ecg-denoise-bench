"""Hafta 3 sonuç özeti: yöntem x gürültü x giriş SNR tablosu ve iki figür.

Proje kökünden: python -B -m src.summarize
Özet ve grafikler varsayılan olarak girdi CSV’sinin klasörüne yazılır.
Benchmark sonuçları okunur; yöntemler veya model yeniden çalıştırılmaz.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_CSV = "summary_method_noise_snr.csv"
FIGURE_PATHS = (Path("figures/boxplot_method_noise.png"), Path("figures/line_method_snr.png"))
NOISE_LABELS = {"bw": "BW · taban kayması", "ma": "MA · kas", "em": "EM · elektrot"}
COLORS = {
    "ecg_clean": "#0072B2", "bandpass": "#D55E00", "wavelet": "#009E73",
    "nlms": "#CC79A7", "dae": "#E69F00",
}
REQUIRED_COLUMNS = {
    "method", "pair_id", "record", "seg_idx", "split", "noise_type", "snr_db",
    "snr_in", "snr_out", "snr_imp", "rmse", "prd", "corr", "time_ms",
}
METRIC_COLUMNS = ("snr_in", "snr_out", "snr_imp", "rmse", "prd", "corr", "time_ms")


def sha256(path):
    """Kayıtlı benchmark dosyasının SHA-256 özetini hesapla."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_results(results, run_meta, dataset_meta):
    """Yanlış veya eksik benchmark çıktısını sessizce özetleme."""
    missing = REQUIRED_COLUMNS - set(results.columns)
    if missing:
        raise ValueError(f"results.csv eksik sütunlar: {sorted(missing)}")
    methods = run_meta["methods"]
    n_pairs = run_meta["test_pairs"]
    if (not methods or n_pairs < 1 or len(results) != n_pairs * len(methods)
            or set(results.method) != set(methods)
            or not results.split.eq("test").all()
            or results.duplicated(["method", "pair_id"]).any()):
        raise ValueError("Benchmark yöntem/çift kapsamı metadata ile uyuşmuyor.")
    expected_records = set(map(str, run_meta["test_records"]))
    if set(results.record.astype(str)) != expected_records:
        raise ValueError("Test kayıtları benchmark metadata ile uyuşmuyor.")
    noise_types = dataset_meta["noise_types"]
    snr_levels = dataset_meta["snr_levels"]
    conditions = {(noise, snr) for noise in noise_types for snr in snr_levels}
    if n_pairs % len(conditions):
        raise ValueError("Test çiftleri koşullara eşit dağılmıyor.")
    group_size = n_pairs // len(conditions)
    reference = None
    for method in methods:
        rows = results.loc[results.method == method]
        # pair_id tüm datasetin kimliğidir; 0..719 olması beklenmez.
        if len(rows) != n_pairs or rows.pair_id.nunique() != n_pairs:
            raise ValueError(f"{method}: test çiftleri eksik veya yinelenmiş.")
        counts = rows.groupby(["noise_type", "snr_db"]).size()
        if set(counts.index) != conditions or not counts.eq(group_size).all():
            raise ValueError(f"{method}: gürültü/SNR kapsamı eksik veya dengesiz.")
        identity = rows[["pair_id", "record", "seg_idx", "noise_type", "snr_db"]].sort_values("pair_id").reset_index(drop=True)
        if reference is None:
            reference = identity
        elif not identity.equals(reference):
            raise ValueError(f"{method}: çift kimlikleri diğer yöntemlerle eşleşmiyor.")
    for metric in METRIC_COLUMNS:
        a = pd.to_numeric(results[metric], errors="coerce").to_numpy(dtype=np.float64)
        if not np.isfinite(a).all():
            raise ValueError(f"{metric}: sonlu olmayan değer var; önce metric_validity.csv dosyasını inceleyin.")
    if not np.allclose(results.snr_out - results.snr_in, results.snr_imp, rtol=0, atol=1e-9):
        raise ValueError("SNR iyileşmesi giriş/çıkış SNR farkıyla uyuşmuyor.")
    return methods, noise_types, snr_levels, group_size


def make_summary(results, methods, noise_types, snr_levels):
    """Her koşulda aritmetik ortalama ve dağılımı kaydet."""
    summary = results.groupby(["method", "noise_type", "snr_db"], sort=False).agg(
        pair_count=("pair_id", "size"),
        snr_in_mean_db=("snr_in", "mean"),
        snr_out_mean_db=("snr_out", "mean"),
        snr_imp_mean_db=("snr_imp", "mean"),
        snr_imp_median_db=("snr_imp", "median"),
        snr_imp_q25_db=("snr_imp", lambda v: v.quantile(0.25)),
        snr_imp_q75_db=("snr_imp", lambda v: v.quantile(0.75)),
        worsening_count=("snr_imp", lambda v: int((v < 0).sum())),
        rmse_mean_mv=("rmse", "mean"),
        prd_mean_pct=("prd", "mean"),
        corr_mean=("corr", "mean"),
        time_mean_ms=("time_ms", "mean"),
    ).reset_index()
    summary["method"] = pd.Categorical(summary.method, categories=methods, ordered=True)
    summary["noise_type"] = pd.Categorical(summary.noise_type, categories=noise_types, ordered=True)
    summary["snr_db"] = pd.Categorical(summary.snr_db, categories=snr_levels, ordered=True)
    summary = summary.sort_values(["method", "noise_type", "snr_db"]).reset_index(drop=True)
    summary["method"] = summary.method.astype(str)
    summary["noise_type"] = summary.noise_type.astype(str)
    summary["snr_db"] = summary.snr_db.astype(int)
    return summary


def draw_figures(results, summary, methods, noise_types, snr_levels, out_dir):
    """Notebook'un aktif çizim arka ucunu değiştirmeden PNG üret."""
    with matplotlib.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False,
                               "axes.spines.right": False, "savefig.facecolor": "white"}):
        _draw_figures(results, summary, methods, noise_types, snr_levels, out_dir)


def _draw_figures(results, summary, methods, noise_types, snr_levels, out_dir):
    """Tüm SNR'ları gösteren kutu grafiği ve SNR'ye göre ortalama eğrileri."""
    figures = Path(out_dir) / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig = Figure(figsize=(16, 5.3), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(noise_types), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, noise in zip(axes, noise_types):
        distributions = [results.loc[(results.method == method) & (results.noise_type == noise), "snr_imp"].to_numpy()
                         for method in methods]
        chart = ax.boxplot(distributions, tick_labels=methods, showfliers=True,
                           flierprops={"markersize": 2.2, "alpha": 0.35},
                           medianprops={"color": "#222222", "linewidth": 1.7},
                           patch_artist=True)
        for patch, method in zip(chart["boxes"], methods):
            patch.set_facecolor(COLORS.get(method, "#777777"))
            patch.set_alpha(0.65)
        ax.axhline(0, color="#333333", ls="--", lw=0.9)
        ax.set_title(NOISE_LABELS.get(noise, noise))
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="x", labelrotation=35)
        ax.set_xlabel("Yöntem")
    axes[0].set_ylabel("SNR iyileşmesi (dB)")
    fig.suptitle("Test çiftleri: yöntem ve gürültü tipine göre dağılım · tüm giriş SNR düzeyleri")
    fig.savefig(Path(out_dir) / FIGURE_PATHS[0], dpi=160)
    fig.clear()

    fig = Figure(figsize=(16, 5.1), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, len(noise_types), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, noise in zip(axes, noise_types):
        for method in methods:
            rows = summary.loc[(summary.method == method) & (summary.noise_type == noise)].sort_values("snr_db")
            ax.plot(rows.snr_db.to_numpy(), rows.snr_imp_mean_db.to_numpy(), marker="o",
                    markersize=5, linewidth=1.8, color=COLORS.get(method), label=method)
        ax.axhline(0, color="#333333", ls="--", lw=0.9)
        ax.set_title(NOISE_LABELS.get(noise, noise))
        ax.set_xlabel("Giriş SNR (dB)")
        ax.set_xticks(snr_levels)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Ortalama SNR iyileşmesi (dB)")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Test çiftleri: gürültü tipi ve giriş SNR düzeyine göre ortalama iyileşme")
    fig.savefig(Path(out_dir) / FIGURE_PATHS[1], dpi=160)
    fig.clear()


def summarize_results(results_path, out_dir=None, *, verbose=True):
    """CLI ve benchmark kaydının çağırdığı ortak raporlama işlevi."""
    source = Path(results_path).resolve()
    out_dir = source.parent if out_dir is None else Path(out_dir).resolve()
    published_dir = (ROOT / "results").resolve()
    reports = (SUMMARY_CSV, *FIGURE_PATHS)
    targets = {(out_dir / report).resolve() for report in reports}
    published_targets = {(published_dir / report).resolve() for report in reports}
    if source != (published_dir / "results.csv").resolve() and (
        out_dir == published_dir or targets & published_targets
    ):
        raise ValueError("Ana results/ klasöründeki raporlar için results/results.csv gerekir. "
                         "Ayrı bir koşuyu özetlemek için --out-dir seçeneğini kaldırın "
                         "veya o koşuya özel bir klasör seçin.")
    if any(out_dir.is_relative_to((ROOT / name).resolve()) for name in ("data", "src", "tests", "notebooks")):
        raise ValueError("Özet çıktısı veri, kaynak veya notebook klasörüne yazılamaz.")
    benchmark_meta_path = source.parent / "benchmark_meta.json"
    if targets.intersection((source, benchmark_meta_path.resolve())):
        raise ValueError("Özet dosyaları benchmark girdilerinin üzerine yazamaz.")
    run_meta = json.loads(benchmark_meta_path.read_text(encoding="utf-8"))
    if sha256(source) != run_meta["results_sha256"]:
        raise ValueError("results.csv benchmark_meta.json dosya özetiyle eşleşmiyor.")
    data_dir = Path(run_meta.get("data_directory", ROOT / "data" / "processed"))
    dataset_meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    if dataset_meta["dataset_id"] != run_meta["dataset_id"]:
        raise ValueError("Benchmark ile mevcut dataset kimliği uyuşmuyor.")
    results = pd.read_csv(source, dtype={"record": str}, float_precision="round_trip")
    methods, noise_types, snr_levels, group_size = validate_results(results, run_meta, dataset_meta)
    summary = make_summary(results, methods, noise_types, snr_levels)
    expected_rows = len(methods) * len(noise_types) * len(snr_levels)
    if len(summary) != expected_rows or not summary.pair_count.eq(group_size).all():
        raise RuntimeError("Özet tablo koşulları eksik.")
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / SUMMARY_CSV
    summary.to_csv(target, index=False)
    draw_figures(results, summary, methods, noise_types, snr_levels, out_dir)
    if verbose:
        print(f"Özet: {len(summary)} koşul; her koşulda {group_size} test çifti.")
        print("Ortalama SNR iyileşmesi (dB), yöntem x gürültü tipi; tüm SNR düzeyleri:")
        display_table = results.groupby(["method", "noise_type"]).snr_imp.mean().unstack("noise_type")
        print(display_table.reindex(index=methods, columns=noise_types).round(2).to_string())
        print(f"Kaydedildi: {target}")
        print("Figürler:", ", ".join(str(out_dir / path) for path in FIGURE_PATHS))
    return summary


def main(argv=None):
    """Sonuç tablosunu okuyup benchmark özetini ve karşılaştırma grafiklerini yaz."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "results.csv",
                        help="Benchmark CSV’si (varsayılan: results/results.csv).")
    parser.add_argument("--out-dir", type=Path,
                        help="Varsayılan: girdi CSV’sinin klasörü. Ana results/ klasörü yalnızca "
                             "results/results.csv için kullanılabilir.")
    args = parser.parse_args(argv)
    return summarize_results(args.results, args.out_dir)


if __name__ == "__main__":
    main()
