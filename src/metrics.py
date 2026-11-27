"""Proje formüllerine göre tek ECG segmentinin hata metrikleri.

Sinyal girdileri aynı uzunlukta, boş olmayan, sonlu gerçek 1-D dizilerdir.
Çıkarma dahil tüm hesaplamalar float64 ile yapılır; girdiler değiştirilmez.
SNR ve PRD, hedefin ortalamasını ayrıca çıkarmaz.
R tepesi metrikleri, anotasyon ve dedektörün örnek indekslerini karşılaştırır;
bu modül sinyalden tepe tespiti yapmaz.
"""

import numpy as np


def _signals(*signals):
    arrays = []
    for signal in signals:
        if np.iscomplexobj(signal):
            raise ValueError("Metrik girdileri gerçek değerli olmalı.")
        try:
            array = np.asarray(signal, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Metrik girdileri sayısal diziler olmalı.") from exc
        if array.ndim != 1 or array.size == 0:
            raise ValueError("Metrik girdileri boş olmayan 1-D diziler olmalı.")
        if not np.isfinite(array).all():
            raise ValueError("Metrik girdileri NaN/sonsuz değer içeremez.")
        # Farkın karesi ve toplamı için float64 aralığında güvenlik payı.
        limit = np.sqrt(np.finfo(np.float64).max) / (4 * np.sqrt(array.size))
        if np.max(np.abs(array)) > limit:
            raise ValueError("Metrik girdileri güvenli float64 hesaplama aralığını aşıyor.")
        if arrays and array.shape != arrays[0].shape:
            raise ValueError("Metrik girdileri aynı uzunlukta olmalı.")
        arrays.append(array)
    return arrays


def _target_energy(c):
    energy = np.sum(c ** 2)
    if energy == 0:
        raise ValueError("SNR ve PRD için temiz hedefin enerjisi pozitif olmalı.")
    return energy


def snr_db(c, y):
    """10 log10(sum(c²) / sum((c-y)²)); kusursuz çıktıda +inf.

    Sıfır enerjili temiz hedef için ValueError verir.
    """
    c, y = _signals(c, y)
    energy = _target_energy(c)
    error = np.sum((c - y) ** 2)
    if error == 0:
        return float("inf")
    return float(10 * (np.log10(energy) - np.log10(error)))


def snr_improvement(c, n, y):
    """SNR(c, y) - SNR(c, n), dB cinsinden.

    Gürültülü giriş n zaten kusursuzsa sonlu bir başlangıç SNR'ı yoktur;
    bu durumda iyileşme hesaplamak yerine ValueError verir.
    """
    c, n, y = _signals(c, n, y)
    snr_in = snr_db(c, n)
    if np.isposinf(snr_in):
        raise ValueError("SNR iyileşmesi için gürültülü giriş hedefle aynı olamaz.")
    return float(snr_db(c, y) - snr_in)


def rmse(c, y):
    """sqrt(mean((c-y)²)); birimi girdilerle aynıdır (projede mV)."""
    c, y = _signals(c, y)
    return float(np.sqrt(np.mean((c - y) ** 2)))


def prd(c, y):
    """100 sqrt(sum((c-y)²) / sum(c²)), yüzde cinsinden.

    Sıfır enerjili temiz hedef için ValueError verir.
    """
    c, y = _signals(c, y)
    energy = _target_energy(c)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        try:
            return float(100 * (np.sqrt(np.sum((c - y) ** 2)) / np.sqrt(energy)))
        except FloatingPointError as exc:
            raise ValueError("PRD sonucu float64 aralığında temsil edilemiyor.") from exc


def corr(c, y):
    """Pearson r; iki girdiden biri sabitse tanımsız olduğundan NaN döner."""
    c, y = _signals(c, y)
    if np.all(c == c[0]) or np.all(y == y[0]):
        return float("nan")
    return float(np.corrcoef(c, y)[0, 1])


def all_metrics(c, n, y):
    """Notebook ile aynı anahtarlarla giriş, çıkış ve hata metriklerini döndür.

    n gürültülü giriş, y temizlenmiş çıktıdır. Tekil fonksiyonların sıfır
    enerji, kusursuz giriş ve sabit sinyal politikaları burada da geçerlidir.
    """
    c, n, y = _signals(c, n, y)
    return {
        "snr_in": snr_db(c, n),
        "snr_out": snr_db(c, y),
        "snr_imp": snr_improvement(c, n, y),
        "rmse": rmse(c, y),
        "prd": prd(c, y),
        "corr": corr(c, y),
    }


def _peak_indices(peaks):
    """Boş listeye izin ver; örnek indekslerini değiştirmeden sırala."""
    array = np.asarray(peaks)
    if array.ndim != 1:
        raise ValueError("R tepeleri 1-D örnek indeksleri olmalı.")
    if array.size == 0:
        return []
    if array.dtype.kind not in "iu" or np.any(array < 0):
        raise ValueError("R tepeleri negatif olmayan tam sayı indeksleri olmalı.")
    indices = sorted(int(value) for value in array)
    if len(set(indices)) != len(indices):
        raise ValueError("Aynı listede yinelenen R tepesi indeksi olamaz.")
    return indices


def match_peaks(true, det, tol=18, *, segment_len=None, edge_margin=0):
    """Anotasyonları ve tespitleri bire bir eşleştir; (TP, FP, FN) döndür.

    true ve det, aynı segmentteki örnek indeksleridir; boş olabilirler.
    abs(true-det) <= tol doğru eşleşmedir. Varsayılan ±18 örnek, projenin
    360 Hz verisinde ±50 ms'dir; başka fs için tol ayrıca verilmelidir.
    Her tepe en fazla bir eşleşmeye katılır. Sıralı iki listeyi soldan sağa
    eşleştirmek, tolerans içinde mümkün olan en fazla TP'yi sağlar.
    segment_len verilirse indeksler [0, segment_len) içinde olmalıdır.
    edge_margin kullanılırsa İKİ liste de aynı yarı açık değerlendirme
    aralığına kırpılır: [edge_margin, segment_len-edge_margin).
    Varsayılan olarak kenar kırpma yapılmaz.
    """
    if (isinstance(tol, (bool, np.bool_))
            or not isinstance(tol, (int, np.integer)) or tol < 0):
        raise ValueError("tol negatif olmayan tam sayı örnek sayısı olmalı.")
    true, det = _peak_indices(true), _peak_indices(det)
    if (isinstance(edge_margin, (bool, np.bool_))
            or not isinstance(edge_margin, (int, np.integer)) or edge_margin < 0):
        raise ValueError("edge_margin negatif olmayan tam sayı olmalı.")
    if segment_len is None:
        if edge_margin:
            raise ValueError("Kenar kırpma için segment_len gerekli.")
    else:
        if (isinstance(segment_len, (bool, np.bool_))
                or not isinstance(segment_len, (int, np.integer))
                or segment_len <= 0 or 2 * edge_margin >= segment_len):
            raise ValueError("segment_len ve edge_margin boş olmayan bir aralık tanımlamalı.")
        if any(p >= segment_len for p in true + det):
            raise ValueError("R tepesi indeksi segment uzunluğunun dışında.")
        true = [p for p in true if edge_margin <= p < segment_len - edge_margin]
        det = [p for p in det if edge_margin <= p < segment_len - edge_margin]
    i = j = tp = 0
    while i < len(true) and j < len(det):
        if abs(true[i] - det[j]) <= tol:
            tp += 1
            i += 1
            j += 1
        elif det[j] < true[i]:
            j += 1
        else:
            i += 1
    return tp, len(det) - tp, len(true) - tp


def _count_ratio(tp, other):
    for count in (tp, other):
        if (isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer)) or count < 0):
            raise ValueError("TP, FP ve FN negatif olmayan tam sayılar olmalı.")
    total = int(tp) + int(other)
    return float(tp / total) if total else float("nan")


def sensitivity(tp, fn):
    """TP / (TP + FN), 0–1 oranı; gerçek atım yoksa NaN."""
    return _count_ratio(tp, fn)


def ppv(tp, fp):
    """TP / (TP + FP), 0–1 oranı; tespit yoksa NaN."""
    return _count_ratio(tp, fp)


def rpeak_metrics(true, det, tol=18, *, segment_len=None, edge_margin=0):
    """Sayımlar ve oranlar; aralık politikası match_peaks ile aynıdır."""
    tp, fp, fn = match_peaks(
        true, det, tol=tol, segment_len=segment_len, edge_margin=edge_margin,
    )
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "sensitivity": sensitivity(tp, fn),
        "ppv": ppv(tp, fp),
    }
