"""English display text for the Streamlit ECG viewer."""

import logging


ENGLISH = {
    "ECG gürültü giderme": "ECG denoising",
    "MIT-BIH + NSTDB · Aynı ECG segmentinde giriş, temiz hedef ve yöntem çıktısı": "MIT-BIH + NSTDB · Noisy input, clean target and denoised output for the same ECG segment",
    "Veri dosyaları doğrulanıyor…": "Verifying data files…",
    "Veri yüklenemedi: {detail}": "Could not load the data: {detail}",
    "Doğrulanmış altı veri dosyası projenin data/processed klasöründe bulunmalı.": "Place the six verified dataset files in the project's data/processed folder.",
    "Örnek seçimi": "Choose a sample",
    "Veri grubu": "Dataset split",
    "Test kayıtları": "Test records",
    "Train kayıtları": "Training records",
    "Train kayıtları DAE eğitiminde kullanıldı; test ECG kayıtları eğitimden ayrıldı.": "The DAE was trained on the training records. The ECG test records were held out.",
    "Kayıt": "Record",
    "{n}. segment · kayıtta {start:g}–{end:g} s": "Segment {n} · {start:g}–{end:g} s within the record",
    "Gürültü tipi": "Noise type",
    "Giriş SNR seviyesi": "Input SNR level",
    "Yöntem": "Method",
    "BW · taban kayması": "BW · baseline wander",
    "MA · kas artefaktı": "MA · muscle artifact",
    "EM · elektrot hareketi": "EM · electrode motion",
    "Bandpass · 0,5–40 Hz": "Bandpass · 0.5–40 Hz",
    "NLMS · referans kanallı": "NLMS · with reference channel",
    "NeuroKit2'nin neurokit temizleme yöntemi.": "NeuroKit2's neurokit denoising method.",
    "0,5–40 Hz Butterworth tasarımı (N=4), ileri–geri filtreleme.": "0.5–40 Hz Butterworth design (N=4), with forward-backward filtering.",
    "sym8, istenen seviye 8 (bu veride etkin 7), soft eşikleme ve taban kaldırma.": "sym8 wavelet with soft thresholding and baseline removal. Level 8 was requested and level 7 is used for these segments.",
    "mu=0,05; M=32. Aynı çiftin NSTDB ikinci kanalı referans olarak kullanılır.": "Step size μ = 0.05 and filter length M = 32. The reference is the second NSTDB channel from the same pair.",
    "Mevcut 15. epoch ConvDAE checkpoint'i; gürültülü pencereyle normalizasyon.": "ConvDAE checkpoint from epoch 15. Normalization uses the noisy window.",
    "Seçilen segment işleniyor…": "Processing the selected segment…",
    "Seçilen yöntem çalıştırılamadı: {detail}": "Could not run the selected method: {detail}",
    "DAE için results/dae.pt ve onunla eşleşen dae_training_meta.json gerekli. Diğer yöntemleri seçebilirsiniz.": "The DAE requires results/dae.pt and the matching dae_training_meta.json. The other methods are available.",
    "Kayıt {record} · Segment {segment} · {noise} · {snr:+d} dB": "Record {record} · Segment {segment} · {noise} · {snr:+d} dB",
    "{method} · {fs} Hz · {seconds:g} saniye · {group} · Çift ID {pair_id}": "{method} · {fs} Hz · {seconds:g} seconds · {group} · Pair ID {pair_id}",
    "Giriş SNR": "Input SNR",
    "Çıkış SNR": "Output SNR",
    "SNR iyileşmesi": "SNR improvement",
    "Bu segmentte temiz hedefe göre toplam karesel hata temizleme sonrasında arttı (negatif SNR iyileşmesi).": "Denoising increased the total squared error relative to the clean target for this segment, so SNR improvement is negative.",
    "Grafikte gösterilen zaman aralığı (s)": "Time range shown in the chart (s)",
    "MIT-BIH atım anotasyonlarını göster": "Show MIT-BIH beat annotations",
    "R tepesi tespitini ve metriklerini göster": "Show R-peak detections and metrics",
    "R tepeleri tespit ediliyor…": "Detecting R peaks…",
    "Grafik için başlangıçtan büyük bir bitiş zamanı seçin.": "Choose an end time later than the start time.",
    "Önce · gürültülü giriş": "Before · Noisy input",
    "Sonra · yöntem çıktısı": "After · Denoised output",
    "Gürültülü giriş": "Noisy input",
    "Yöntem çıktısı": "Denoised output",
    "Temiz hedef": "Clean target",
    "R anotasyonu · MIT-BIH": "R-peak annotation · MIT-BIH",
    "R tespiti · neurokit": "R-peak detection · neurokit",
    "R tespiti": "R-peak detection",
    "Zaman (s)": "Time (s)",
    "Genlik (mV)": "Amplitude (mV)",
    "İki panel aynı genlik ölçeğini kullanır. Yakınlaştırma yalnız grafiği değiştirir; bütün metrikler 10 saniyenin tamamından hesaplanır.": "Both panels use the same amplitude scale. All metrics use the full 10-second segment at any zoom level.",
    "Turuncu noktalar temiz hedefteki MIT-BIH referans anotasyonları, mavi çarpılar ilgili panelin sinyalinde neurokit tarafından tespit edilen tepelerdir. Bu işaretler TP/FP sınıfını göstermez.": "Orange dots mark the MIT-BIH reference annotations on the clean target. Blue crosses mark peaks detected by neurokit on the signal in that panel, regardless of match status.",
    "Temiz hedefe göre metrikler": "Metrics against the clean target",
    "Sinyal": "Signal",
    "Korelasyon": "Correlation",
    "RMSE ve PRD için düşük, korelasyon ve SNR için yüksek değer daha iyidir. Bu tablo dalga şekli kalitesini gösterir; atım tespiti ayrı bölümde değerlendirilir.": "Lower RMSE and PRD and higher correlation and SNR indicate better waveform agreement. Beat detection has its own metrics below.",
    "R tepesi değerlendirmesi yapılamadı: {detail}": "Could not evaluate R-peak detection: {detail}",
    "R tepesi tespitine etkisi": "Effect on R-peak detection",
    "MIT-BIH referans atım sayısı: {count} · Bire bir eşleştirme: ±{tolerance} örnek (50 ms) · Kenar kırpma: 0": "MIT-BIH reference beats: {count} · One-to-one matching: ±{tolerance} samples (50 ms) · Edge trim: 0",
    "Giriş sensitivity": "Input sensitivity",
    "Çıkış sensitivity": "Output sensitivity",
    "Giriş PPV": "Input PPV",
    "Çıkış PPV": "Output PPV",
    "Tanımsız": "Undefined",
    "Tespit sayısı": "Detections",
    "TP: doğru eşleşen tepe · FP: fazladan tespit · FN: kaçırılan referans atım. Sensitivity = TP / (TP + FN), PPV = TP / (TP + FP). Oranlar yüzde olarak gösterilir; payda sıfırsa Tanımsız yazılır.": "TP is a matched peak, FP an unmatched detection and FN a missed reference beat. Sensitivity = TP / (TP + FN) and PPV = TP / (TP + FP). Rates appear as percentages or as Undefined when the denominator is zero.",
    "Giriş ve çıktı aynı sabit neurokit dedektörüyle, ek temizleme, artefakt düzeltmesi veya tepe kaydırması yapılmadan değerlendirilir. Sonuç tek segment içindir; 50 ms toleransla doğru eşleşme, HRV zamanlama doğruluğunun ayrıca ölçüldüğü anlamına gelmez.": "The same neurokit detector evaluates the input and output without additional denoising, artifact correction or peak shifting. Results cover one segment. The ±50 ms matching criterion measures detection agreement. HRV timing accuracy requires separate evaluation.",
    "Veri ve yöntem bilgisi": "Dataset and method details",
    "200 temiz segment · {pairs} çift · seed {seed} · kayıt bazında train/test ayrımı": "200 clean segments · {pairs} pairs · seed {seed} · train/test split by record",
    "Seçim tek segmentlik incelemedir; yöntemlerin genel karşılaştırması 720 test çiftindeki benchmark sonuçlarına dayanır.": "This view shows one segment. The benchmark compares methods across 720 test pairs.",
    "Bilinmeyen gürültü giderme yöntemi.": "Unknown denoising method.",
    "Bu seçim için tek bir veri çifti bulunamadı.": "The selection does not match exactly one pair.",
    "Seçilen çift manifestte bulunamadı.": "The selected pair is missing from the manifest.",
    "Yöntem, segmentle aynı uzunlukta sonlu float32 çıktı vermedi.": "The method did not return a finite float32 segment of the expected length.",
    "R tepesi anotasyonları temiz segment sayısıyla uyuşmuyor.": "The R-peak annotations do not match the number of clean segments.",
    "R tepesi değerlendirmesi için tek bir çift bulunmalı.": "R-peak evaluation requires exactly one matching pair.",
    "Benchmark gerçek MIT-BIH/NSTDB verisi gerektirir.": "The benchmark requires real MIT-BIH/NSTDB data.",
    "Dataset dosya özeti listesi eksik veya beklenmedik.": "The dataset hash list is incomplete or unexpected.",
    "Dataset dosyaları metadata SHA-256 özetleriyle eşleşmiyor.": "Dataset files do not match their recorded SHA-256 hashes.",
    "dataset_id tutarsız.": "The dataset ID is inconsistent.",
    "Dataset boyutları metadata ile uyuşmuyor.": "Dataset dimensions do not match the metadata.",
    "Dataset sonlu float32 sinyaller içermeli.": "The dataset must contain finite float32 signals.",
    "Kayıt bazlı train/test ayrımı metadata ile uyuşmuyor.": "The record-level train/test split does not match the metadata.",
    "DAE eğitim metadata'sı veri/model protokolüyle eşleşmiyor.": "The DAE training metadata does not match the dataset and model protocol.",
    "DAE girdisinin fs/uzunluğu eğitim protokolüyle uyuşmuyor.": "The DAE input sampling rate or length does not match its training protocol.",
    "DAE girdisi NaN/inf içeremez.": "The DAE requires a finite input.",
    "DAE geçersiz çıktı üretti.": "The DAE produced an invalid output."
}


def error_detail(exc, language):
    """Show local diagnostics in Turkish and readable error summaries in English."""
    detail = str(exc)
    if language == "tr":
        return detail
    if isinstance(exc, FileNotFoundError) and exc.filename is not None:
        return f"File not found: {exc.filename}"
    if detail in ENGLISH:
        return ENGLISH[detail]
    if detail.startswith("R tepesi tespiti/eşleştirmesi başarısız: ") and exc.__cause__ is not None:
        return error_detail(exc.__cause__, language)
    logging.getLogger(__name__).warning("ECG viewer diagnostic: %s", exc)
    return f"{type(exc).__name__}. See the Streamlit log for details."

