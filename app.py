"""Hafta 4 ECG görüntüleyicisi. Çalıştırma: python -m streamlit run app.py

Mevcut veri ve checkpoint salt okunur kullanılır. Seçilen tek çift işlenir;
eğitim, veri üretimi veya benchmark sonuçlarını kaydetme işlemi yapılmaz.
"""

from functools import partial
from pathlib import Path
import json

import numpy as np
import pandas as pd
import neurokit2 as nk
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.benchmark import DATA_FILES, METHOD_NAMES, build_methods, load_dataset
from src.metrics import all_metrics, rpeak_metrics
from src.viewer_text import ENGLISH, error_detail


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
CHECKPOINT = ROOT / "results" / "dae.pt"
TRAINING_META = ROOT / "results" / "dae_training_meta.json"
METHOD_LABELS = {
    "ecg_clean": "NeuroKit2 · ecg_clean",
    "bandpass": "Bandpass · 0,5–40 Hz",
    "wavelet": "Wavelet · sym8",
    "nlms": "NLMS · referans kanallı",
    "dae": "Autoencoder · ConvDAE",
}
METHOD_DETAILS = {
    "ecg_clean": "NeuroKit2'nin neurokit temizleme yöntemi.",
    "bandpass": "0,5–40 Hz Butterworth tasarımı (N=4), ileri–geri filtreleme.",
    "wavelet": "sym8, istenen seviye 8 (bu veride etkin 7), soft eşikleme ve taban kaldırma.",
    "nlms": "mu=0,05; M=32. Aynı çiftin NSTDB ikinci kanalı referans olarak kullanılır.",
    "dae": "Mevcut 15. epoch ConvDAE checkpoint'i; gürültülü pencereyle normalizasyon.",
}
NOISE_LABELS = {"bw": "BW · taban kayması", "ma": "MA · kas artefaktı", "em": "EM · elektrot hareketi"}


def file_signature(paths):
    """Dosya değiştiğinde veri/model ve çıkarım önbelleklerini yenile."""
    return tuple((str(path), path.stat().st_mtime_ns, path.stat().st_size) for path in paths)


@st.cache_resource(show_spinner=False, max_entries=2)
def viewer_data(signature):
    """SHA-256 ve kayıt ayrımı doğrulanmış, salt okunur sinyalleri paylaş."""
    return load_dataset(DATA_DIR)


@st.cache_resource(show_spinner=False, max_entries=8)
def viewer_method(method, signature, model_signature):
    """Seçilen yöntemi doğrulanmış veri ve gerekiyorsa kayıtlı modelle hazırla."""
    meta, _, _, _, _, hashes = viewer_data(signature)
    if method not in METHOD_NAMES:
        raise ValueError("Bilinmeyen gürültü giderme yöntemi.")
    if method == "dae":
        # Önce benchmark/baselines içe aktarılır; mevcut bilimsel Python ortamının
        # yükleme sırası korunur. Kaydedilmiş model yalnız çıkarım için açılır.
        import torch

        torch.set_num_threads(4)
        with torch.random.fork_rng(devices=[]):
            methods, _ = build_methods([method], meta, hashes, CHECKPOINT, TRAINING_META)
    else:
        methods, _ = build_methods([method], meta, hashes, CHECKPOINT, TRAINING_META)
    return methods[method]


def select_pair(manifest, record, segment, noise, snr):
    """Kontrolleri tek bir gerçek manifest satırıyla eşleştir."""
    selected = manifest.loc[
        manifest.record.astype(str).eq(str(record)) & manifest.seg_idx.eq(segment)
        & manifest.noise_type.eq(noise) & manifest.snr_db.eq(snr)
    ]
    if len(selected) != 1:
        raise ValueError("Bu seçim için tek bir veri çifti bulunamadı.")
    return selected.iloc[0]


@st.cache_data(show_spinner=False, max_entries=64)
def evaluate_selection(signature, method, model_signature, pair_id):
    """Önbellekte en çok 64 tek segment çıktısı tut; dataset dizilerini değiştirme."""
    meta, manifest, clean, noisy, reference, _ = viewer_data(signature)
    rows = manifest.loc[manifest.pair_id.eq(pair_id)]
    if len(rows) != 1:
        raise ValueError("Seçilen çift manifestte bulunamadı.")
    row = rows.iloc[0]
    c = clean[int(row.clean_idx)]
    x = noisy[int(row.pair_id)]
    fn = viewer_method(method, signature, model_signature)
    y = fn(np.array(x, copy=True), meta["fs"], np.array(reference[int(row.pair_id)], copy=True))
    if not isinstance(y, np.ndarray) or y.shape != x.shape or y.dtype != np.float32 or not np.isfinite(y).all():
        raise ValueError("Yöntem, segmentle aynı uzunlukta sonlu float32 çıktı vermedi.")
    return y, all_metrics(c, x, x), all_metrics(c, x, y)


@st.cache_data(show_spinner=False, max_entries=2)
def viewer_annotations(signature):
    """Dataset yüklemesinde dosya özeti doğrulanmış anotasyonları oku."""
    meta, *_ = viewer_data(signature)
    annotations = json.loads((DATA_DIR / "rpeaks.json").read_text(encoding="utf-8"))
    if not isinstance(annotations, list) or len(annotations) != meta["clean_count"]:
        raise ValueError("R tepesi anotasyonları temiz segment sayısıyla uyuşmuyor.")
    return annotations


def score_peak_detection(samples, annotations, fs):
    """Hafta 3 ile aynı sabit dedektör ve tam segment eşleştirme protokolü."""
    try:
        _, info = nk.ecg_peaks(np.array(samples, copy=True), sampling_rate=fs,
                               method="neurokit", correct_artifacts=False, show=False)
        detected = np.asarray(info["ECG_R_Peaks"])
        # Tamsayıya dönüştürmeden önce tepe indekslerini doğrula.
        scores = rpeak_metrics(annotations, detected, tol=int(round(.05 * fs)),
                               segment_len=len(samples), edge_margin=0)
    except Exception as exc:
        raise RuntimeError(f"R tepesi tespiti/eşleştirmesi başarısız: {exc}") from exc
    return {"detected": detected, **scores}


@st.cache_data(show_spinner=False, max_entries=64)
def evaluate_peak_selection(signature, method, model_signature, pair_id):
    """Aynı pair_id ve clean_idx ile, zoom'dan bağımsız önce/sonra tespiti."""
    meta, manifest, _, noisy, _, _ = viewer_data(signature)
    rows = manifest.loc[manifest.pair_id.eq(pair_id)]
    if len(rows) != 1:
        raise ValueError("R tepesi değerlendirmesi için tek bir çift bulunmalı.")
    row = rows.iloc[0]
    annotations = viewer_annotations(signature)[int(row.clean_idx)]
    output, _, _ = evaluate_selection(signature, method, model_signature, pair_id)
    return {
        "before": score_peak_detection(noisy[int(row.pair_id)], annotations, meta["fs"]),
        "after": score_peak_detection(output, annotations, meta["fs"]),
        "reference_count": len(annotations), "tol_samples": int(round(.05 * meta["fs"])),
    }


def peak_metrics_table(evaluation, *, language="tr"):
    """Oranları yalnız gösterimde yüzdeye çevir; tanımsız değerleri koru."""
    t = partial(translate, language=language)
    return pd.DataFrame([
        {t("Sinyal"): t(label),
         t("Tespit sayısı"): scores["tp"] + scores["fp"],
         "TP": scores["tp"], "FP": scores["fp"], "FN": scores["fn"],
         "Sensitivity (%)": 100 * scores["sensitivity"], "PPV (%)": 100 * scores["ppv"]}
        for label, scores in (("Gürültülü giriş", evaluation["before"]), ("Yöntem çıktısı", evaluation["after"]))
    ])


def comparison_figure(clean, noisy, output, fs, time_range, peaks=(), *, detected_peaks=None, language="tr"):
    """İki panelde aynı zaman ve genlik ölçeği; yakınlaştırma sinyalleri kırpmaz."""
    t = partial(translate, language=language)
    start, stop = time_range
    duration = len(clean) / fs
    if not 0 <= start < stop <= duration:
        raise ValueError("Grafik için başlangıçtan büyük bir bitiş zamanı seçin.")
    times = np.arange(len(clean)) / fs
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, shared_yaxes="all",
                        vertical_spacing=.13,
                        subplot_titles=(t("Önce · gürültülü giriş"), t("Sonra · yöntem çıktısı")))
    detection_legend_added = False
    for panel, samples, label, color in (
        (1, noisy, t("Gürültülü giriş"), "#8B3B89"), (2, output, t("Yöntem çıktısı"), "#008C95"),
    ):
        fig.add_trace(go.Scatter(x=times, y=samples, name=label, mode="lines",
                                line={"color": color, "width": 1.2},
                                hovertemplate="%{x:.3f} s · %{y:.3f} mV<extra>%{fullData.name}</extra>"), row=panel, col=1)
        fig.add_trace(go.Scatter(x=times, y=clean, name=t("Temiz hedef"), mode="lines",
                                line={"color": "#17202A", "width": 1.4},
                                showlegend=panel == 1,
                                hovertemplate="%{x:.3f} s · %{y:.3f} mV<extra>" + t("Temiz hedef") + "</extra>"), row=panel, col=1)
        indices = np.asarray(peaks, dtype=int)
        if indices.size:
            fig.add_trace(go.Scatter(x=times[indices], y=clean[indices], name=t("R anotasyonu · MIT-BIH"),
                                    mode="markers", marker={"color": "#D55E00", "size": 6},
                                    showlegend=panel == 1), row=panel, col=1)
        if detected_peaks is not None:
            indices = np.asarray(detected_peaks[panel - 1], dtype=int)
            if indices.size:
                fig.add_trace(go.Scatter(x=times[indices], y=np.asarray(samples)[indices],
                                        name=t("R tespiti · neurokit"), mode="markers",
                                        marker={"color": "#0072B2", "symbol": "x", "size": 8},
                                        showlegend=not detection_legend_added,
                                        hovertemplate="%{x:.3f} s · %{y:.3f} mV<extra>" + t("R tespiti") + "</extra>"), row=panel, col=1)
                detection_legend_added = True
    # Temizleme öncesi ve sonrası grafikler aynı genlik ölçeğini kullanır.
    visible = (times >= start) & (times <= stop)
    values = np.concatenate([np.asarray(s)[visible] for s in (clean, noisy, output)])
    low, high = float(values.min()), float(values.max())
    padding = max(.05 * (high - low), .01)
    fig.update_xaxes(range=[start, stop], title_text=t("Zaman (s)"), row=2, col=1)
    fig.update_xaxes(range=[start, stop], row=1, col=1)
    fig.update_yaxes(range=[low - padding, high + padding], title_text=t("Genlik (mV)"))
    fig.update_layout(height=700, template="plotly_white",
                      margin={"l": 20, "r": 20, "t": 45, "b": 110},
                      legend={"orientation": "h", "y": -.14, "yanchor": "top", "x": 0, "font": {"size": 11}},
                      hovermode="x unified")
    return fig


def translate(text, *, language, **values):
    template = ENGLISH.get(text, text) if language == "en" else text
    return template.format(**values) if values else template


def number(value, digits=2, *, language="tr"):
    """Format a metric for the selected display language."""
    if np.isnan(value):
        return translate("Tanımsız", language=language)
    if np.isinf(value):
        return "+∞" if value > 0 else "−∞"
    formatted = f"{value:.{digits}f}"
    return formatted if language == "en" else formatted.replace(".", ",")


def preserve_selection():
    # Streamlit 1.51 can identify a selectbox by its displayed options.
    for key in ("split", "record", "segment", "noise", "snr", "method",
                "time_range", "annotations", "rpeak_analysis"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]


def main():
    """Show waveforms and metrics for the selected ECG pair."""
    language = st.session_state.get("language", "tr")
    t = partial(translate, language=language)
    fmt = partial(number, language=language)
    st.set_page_config(page_title=t("ECG gürültü giderme"), page_icon="📈", layout="wide")
    with st.sidebar:
        st.selectbox("Dil / Language", ("tr", "en"), key="language",
                     format_func={"tr": "Türkçe", "en": "English"}.__getitem__,
                     on_change=preserve_selection)
    st.title(t("ECG gürültü giderme"))
    st.caption(t("MIT-BIH + NSTDB · Aynı ECG segmentinde giriş, temiz hedef ve yöntem çıktısı"))
    try:
        signature = file_signature([DATA_DIR / name for name in DATA_FILES])
        with st.spinner(t("Veri dosyaları doğrulanıyor…")):
            meta, manifest, clean, noisy, _, _ = viewer_data(signature)
    except (OSError, ValueError, KeyError) as exc:
        st.error(t("Veri yüklenemedi: {detail}", detail=error_detail(exc, language)))
        st.info(t("Doğrulanmış altı veri dosyası projenin data/processed klasöründe bulunmalı."))
        return

    with st.sidebar:
        st.header(t("Örnek seçimi"))
        group = st.selectbox(t("Veri grubu"), ["test", "train"], key="split",
                             format_func=lambda value: t("Test kayıtları" if value == "test" else "Train kayıtları"))
        st.caption(t("Train kayıtları DAE eğitiminde kullanıldı; test ECG kayıtları eğitimden ayrıldı."))
        records = sorted(manifest.loc[manifest.split.eq(group), "record"].astype(str).unique())
        record = st.selectbox(t("Kayıt"), records, key="record")
        candidates = manifest.loc[manifest.record.astype(str).eq(record)]
        segments = sorted(map(int, candidates.seg_idx.unique()))
        segment = st.selectbox(t("Segment"), segments, key="segment",
                               format_func=lambda i: t("{n}. segment · kayıtta {start:g}–{end:g} s",
                                                       n=i + 1, start=i * meta["seg_sec"], end=(i + 1) * meta["seg_sec"]))
        candidates = candidates.loc[candidates.seg_idx.eq(segment)]
        noises = [n for n in meta["noise_types"] if n in set(candidates.noise_type)]
        noise = st.selectbox(t("Gürültü tipi"), noises, index=noises.index("ma") if "ma" in noises else 0,
                             format_func=lambda n: t(NOISE_LABELS[n]), key="noise")
        levels = sorted(map(int, candidates.loc[candidates.noise_type.eq(noise), "snr_db"].unique()))
        snr = st.selectbox(t("Giriş SNR seviyesi"), levels, index=levels.index(6) if 6 in levels else 0,
                           format_func=lambda s: f"{s:+d} dB", key="snr")
        method = st.selectbox(t("Yöntem"), METHOD_NAMES, index=1,
                              format_func=lambda m: t(METHOD_LABELS[m]), key="method")
        st.caption(t(METHOD_DETAILS[method]))

    try:
        row = select_pair(manifest, record, segment, noise, snr)
        model_signature = file_signature([CHECKPOINT, TRAINING_META]) if method == "dae" else ()
        with st.spinner(t("Seçilen segment işleniyor…")):
            output, before, after = evaluate_selection(signature, method, model_signature, int(row.pair_id))
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        st.error(t("Seçilen yöntem çalıştırılamadı: {detail}", detail=error_detail(exc, language)))
        if method == "dae":
            st.info(t("DAE için results/dae.pt ve onunla eşleşen dae_training_meta.json gerekli. Diğer yöntemleri seçebilirsiniz."))
        return

    st.subheader(t("Kayıt {record} · Segment {segment} · {noise} · {snr:+d} dB",
                   record=record, segment=segment + 1, noise=noise.upper(), snr=snr))
    st.caption(t("{method} · {fs} Hz · {seconds:g} saniye · {group} · Çift ID {pair_id}",
                 method=t(METHOD_LABELS[method]), fs=meta["fs"], seconds=meta["seg_len"] / meta["fs"],
                 group=group.upper(), pair_id=int(row.pair_id)))
    columns = st.columns(3)
    columns[0].metric(t("Giriş SNR"), fmt(before["snr_out"]) + " dB")
    columns[1].metric(t("Çıkış SNR"), fmt(after["snr_out"]) + " dB")
    columns[2].metric(t("SNR iyileşmesi"), fmt(after["snr_imp"]) + " dB")
    if after["snr_imp"] < 0:
        st.info(t("Bu segmentte temiz hedefe göre toplam karesel hata temizleme sonrasında arttı (negatif SNR iyileşmesi)."))

    duration = float(meta["seg_len"] / meta["fs"])
    time_range = st.slider(t("Grafikte gösterilen zaman aralığı (s)"), 0.0, duration, (0.0, duration), .1, key="time_range")
    show_peaks = st.checkbox(t("MIT-BIH atım anotasyonlarını göster"), value=False, key="annotations")
    show_detection = st.checkbox(t("R tepesi tespitini ve metriklerini göster"), value=True, key="rpeak_analysis")
    peaks = ()
    peak_evaluation, peak_error = None, None
    try:
        if show_peaks:
            peaks = viewer_annotations(signature)[int(row.clean_idx)]
        if show_detection:
            with st.spinner(t("R tepeleri tespit ediliyor…")):
                peak_evaluation = evaluate_peak_selection(signature, method, model_signature, int(row.pair_id))
    except (OSError, ValueError, KeyError, RuntimeError, IndexError) as exc:
        peak_error = exc
    if time_range[0] >= time_range[1]:
        st.info(t("Grafik için başlangıçtan büyük bir bitiş zamanı seçin."))
    else:
        fig = comparison_figure(clean[int(row.clean_idx)], noisy[int(row.pair_id)], output,
                                meta["fs"], time_range, peaks, language=language,
                                detected_peaks=None if peak_evaluation is None else
                                (peak_evaluation["before"]["detected"], peak_evaluation["after"]["detected"]))
        st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})
    st.caption(t("İki panel aynı genlik ölçeğini kullanır. Yakınlaştırma yalnız grafiği değiştirir; "
                 "bütün metrikler 10 saniyenin tamamından hesaplanır."))
    if show_peaks or show_detection:
        st.caption(t("Turuncu noktalar temiz hedefteki MIT-BIH referans anotasyonları, mavi çarpılar ilgili "
                     "panelin sinyalinde neurokit tarafından tespit edilen tepelerdir. Bu işaretler TP/FP sınıfını göstermez."))

    st.subheader(t("Temiz hedefe göre metrikler"))
    comparison = pd.DataFrame([
        {t("Sinyal"): t(label), "SNR (dB)": scores["snr_out"], "RMSE (mV)": scores["rmse"],
         "PRD (%)": scores["prd"], t("Korelasyon"): scores["corr"]}
        for label, scores in (("Gürültülü giriş", before), ("Yöntem çıktısı", after))
    ])
    formats = {"SNR (dB)": fmt, "RMSE (mV)": partial(fmt, digits=4),
               "PRD (%)": fmt, t("Korelasyon"): partial(fmt, digits=4)}
    st.dataframe(comparison.style.format(formats), hide_index=True, width="stretch")
    st.caption(t("RMSE ve PRD için düşük, korelasyon ve SNR için yüksek değer daha iyidir. "
                 "Bu tablo dalga şekli kalitesini gösterir; atım tespiti ayrı bölümde değerlendirilir."))
    if peak_error is not None:
        st.error(t("R tepesi değerlendirmesi yapılamadı: {detail}", detail=error_detail(peak_error, language)))
    if show_detection and peak_evaluation is not None:
        st.subheader(t("R tepesi tespitine etkisi"))
        st.caption(t("MIT-BIH referans atım sayısı: {count} · "
                     "Bire bir eşleştirme: ±{tolerance} örnek (50 ms) · Kenar kırpma: 0",
                     count=peak_evaluation["reference_count"], tolerance=peak_evaluation["tol_samples"]))
        for column, (label, source, metric) in zip(st.columns(4), (
            ("Giriş sensitivity", "before", "sensitivity"), ("Çıkış sensitivity", "after", "sensitivity"),
            ("Giriş PPV", "before", "ppv"), ("Çıkış PPV", "after", "ppv"),
        )):
            value = peak_evaluation[source][metric]
            column.metric(t(label), t("Tanımsız") if np.isnan(value) else fmt(100 * value) + " %")
        peak_table = peak_metrics_table(peak_evaluation, language=language)
        st.dataframe(peak_table.style.format({"Sensitivity (%)": fmt, "PPV (%)": fmt}),
                     hide_index=True, width="stretch")
        st.caption(t("TP: doğru eşleşen tepe · FP: fazladan tespit · FN: kaçırılan referans atım. "
                     "Sensitivity = TP / (TP + FN), PPV = TP / (TP + FP). Oranlar yüzde olarak gösterilir; "
                     "payda sıfırsa Tanımsız yazılır."))
        st.caption(t("Giriş ve çıktı aynı sabit neurokit dedektörüyle, ek temizleme, artefakt düzeltmesi veya "
                     "tepe kaydırması yapılmadan değerlendirilir. Sonuç tek segment içindir; 50 ms toleransla "
                     "doğru eşleşme, HRV zamanlama doğruluğunun ayrıca ölçüldüğü anlamına gelmez."))
    with st.expander(t("Veri ve yöntem bilgisi")):
        st.write(t("200 temiz segment · {pairs} çift · seed {seed} · kayıt bazında train/test ayrımı",
                   pairs=meta["pair_count"], seed=meta["seed"]))
        st.write(t(METHOD_DETAILS[method]))
        st.write(t("Seçim tek segmentlik incelemedir; yöntemlerin genel karşılaştırması 720 test çiftindeki benchmark sonuçlarına dayanır."))


if __name__ == "__main__":
    main()
