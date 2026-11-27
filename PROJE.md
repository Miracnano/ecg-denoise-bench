# ECG Gürültü Giderme Karşılaştırma Ortamı (Staj Projesi)

**Süre:** 4 hafta
**Çıktı:** Tek komutla çalışan bir repo, sonuç tablosu, figürler ve küçük bir Streamlit arayüzü
**Mentor:** Ömer Yalçın (haftalık 30 dk kontrol toplantısı)

---

## 1. Projenin amacı

Elektrokardiyogram (ECG) sinyalleri ölçüm sırasında çeşitli gürültülerle bozulur: hastanın nefes alması, kas hareketleri, elektrotların oynaması, şebeke paraziti. Bu gürültüler kalp atımlarını (R tepelerini) tespit etmeyi ve kalp hızı değişkenliği (HRV) gibi analizleri zorlaştırır.

Bu projede şu soruya cevap arıyoruz:

> Klasik gürültü giderme yöntemleri (bandpass filtre, wavelet, adaptif filtre) ve basit bir derin öğrenme modeli, farklı gürültü tipleri ve farklı gürültü seviyelerinde ne kadar iyi çalışıyor?

Bunun için tekrar üretilebilir bir **benchmark ortamı** kuracaksın. Bu ortam ileride daha gelişmiş modelleri (diffusion, transformer) aynı koşullarda karşılaştırmak için kullanılacak. Yani yaptığın iş doğrudan araştırma projesine girecek.

Bu proje bir web sitesi projesi değil; ama sonunda web deneyimini kullanabileceğin bir Streamlit arayüzü var.

---

## 2. Veri seti

Tüm veriler açık kaynak ve PhysioNet üzerinden ücretsiz indirilebilir. Hasta verisi izni gerekmez.

### 2.1 MIT-BIH Arrhythmia Database (temiz sinyal kaynağı)

- Link: https://physionet.org/content/mitdb/1.0.0/
- 48 kayıt, her biri 30 dakika, 2 kanal (genelde MLII ve V1/V5)
- Örnekleme frekansı: **360 Hz**
- Birim: mV
- Her kayıtta kardiyologların işaretlediği **atım anotasyonları** var (R tepesinin yeri ve atım tipi). Bunları R tepesi tespit doğruluğunu ölçmek için kullanacağız.
- Bu projede kullanacağımız kayıtlar: `100, 101, 103, 105, 111, 113, 117, 119, 121, 123` (ilk kanal, MLII)

### 2.2 MIT-BIH Noise Stress Test Database, NSTDB (gürültü kaynağı)

- Link: https://physionet.org/content/nstdb/1.0.0/
- Gerçek ortamda kaydedilmiş üç gürültü kaydı, her biri 30 dakika, 2 kanal, 360 Hz:
  - `bw` : **baseline wander**, nefes ve hareketten kaynaklanan yavaş taban hattı kayması (< 1 Hz)
  - `ma` : **muscle artifact**, kas kasılmasından kaynaklanan EMG gürültüsü (geniş bant, patlamalı)
  - `em` : **electrode motion**, elektrot hareketinden kaynaklanan gürültü (en zor tip, QRS'e benzeyebilir)
- Bu gürültüleri temiz sinyale kontrollü miktarda ekleyerek "temiz / gürültülü" çiftler üreteceğiz.

### 2.3 Veri erişimi

Python'da `wfdb` kütüphanesi ile tek satırda indirilir:

```python
import wfdb
rec = wfdb.rdrecord('100', pn_dir='mitdb')          # sinyal
ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')      # anotasyon
bw  = wfdb.rdrecord('bw', pn_dir='nstdb')           # gürültü
```

---

## 3. Temel kavramlar (ilk hafta okunacak)

Aşağıdaki kavramları anlamadan kodu yazma. Her birini kendi cümlelerinle bir paragrafta açıklayabilmelisin.

| Kavram | Ne demek | Nerede kullanacaksın |
|---|---|---|
| Örnekleme frekansı (fs) | Saniyede kaç örnek alındığı (360 Hz) | Filtre tasarımı, saniyeyi örneğe çevirme |
| P-QRS-T dalgaları | Bir kalp atımının bileşenleri, R tepesi en belirgin olan | R tepesi tespiti |
| SNR (dB) | Sinyal gücünün gürültü gücüne oranı, logaritmik | Gürültü seviyesini kontrol etmek |
| Bandpass filtre | Belirli frekans aralığını geçiren filtre (0.5 - 40 Hz) | Baseline 0 (ecg_clean) ve 1 |
| Wavelet dönüşümü | Sinyali farklı ölçeklerde ayrıştırma | Baseline 2 |
| Adaptif filtre (LMS / NLMS) | Referans gürültü kanalı kullanarak katsayılarını kendi güncelleyen filtre | Baseline 3 |
| Denoising autoencoder | Gürültülü girdiden temiz çıktı üretmeyi öğrenen sinir ağı | Model 5 |
| RMSE, PRD, korelasyon | Çıktının temiz sinyale ne kadar yakın olduğunu ölçen metrikler | Karşılaştırma tablosu |

---

## 4. Adım adım plan

### Hafta 1: Veriyi tanı (ilk 2-3 gün) + ilk baseline

NeuroKit2'yi zaten kullandığın için ECG okuma ve R tepesi tespiti kısmını hızlı geçebilirsin; asıl vakti gürültüyü anlamaya ve ilk filtreye ayır.

**Yapacakların**
1. Python ortamını kur: `numpy scipy pandas matplotlib wfdb PyWavelets neurokit2 streamlit torch`
2. `01_veri_hazirlama.ipynb` notebook'unu baştan sona çalıştır ve her hücreyi anla. Bildiğin yerleri (ecg_peaks vs.) atla, SNR ve gürültü ekleme bölümünde dur.
3. Üç gürültü kaydını (bw, ma, em) ayrı ayrı çiz, frekans spektrumunda (FFT / Welch) incele. Temiz ECG spektrumuyla nerede çakıştıklarını yaz.
4. Temiz sinyale 6 dB SNR ile `ma` gürültüsü ekle, öncesi ve sonrasını üst üste çiz.
5. İlk baseline: `nk.ecg_clean` ile temizle, SNR iyileşmesini hesapla. Bu senin referans noktan; kendi yazacağın her yöntem bunu geçmeye çalışacak.

**Bakacakların**
- `nk.ecg_clean` varsayılan yöntemde ne yapıyor? (kaynak koduna bak: hangi filtre, hangi kesim frekansı)
- MIT-BIH anotasyon sembolleri ne anlama geliyor? (`N` normal atım, `V` ventriküler erken atım vs.)
- `bw` gürültüsünün enerjisi hangi frekanslarda toplanıyor? `ma` ve `em` için aynı soru.

**Hafta sonu çıktısı:** Grafikler, kısa yorumlar ve `ecg_clean` ile ilk SNR iyileşme sayıları.

### Hafta 2: Veri üretici + klasik baseline'lar

**Yapacakların**
1. `01_veri_hazirlama.ipynb` içindeki veri üretim adımını `src/make_dataset.py` scriptine taşı. Script:
   - 10 saniyelik pencereler kessin
   - her pencereye 3 gürültü tipi x 4 SNR seviyesi (-6, 0, 6, 12 dB) gürültü eklesin
   - sabit `seed` kullansın (tekrar üretilebilirlik)
   - `data/processed/` altına `.npy` dosyaları ve `manifest.csv` yazsın
2. Dört klasik baseline'ı `src/baselines.py` içine aynı imzayla yaz:
   ```python
   def denoise_nk(x, fs): ...          # nk.ecg_clean sarmalayıcı, hazır kütüphane referansı
   def denoise_bandpass(x, fs): ...
   def denoise_wavelet(x, fs): ...
   def denoise_nlms(x, fs, ref): ...
   ```
3. Her yöntemi tek bir segment üzerinde dene, öncesi/sonrası grafiğini çiz.

**Bakacakların**
- Bandpass filtrede kesim frekansları neden 0.5 ve 40 Hz? 0.05 veya 100 yapınca ne değişiyor?
- `filtfilt` ile `lfilter` arasındaki fark ne? (ipucu: faz gecikmesi)
- Wavelet'te hangi dalgacık ailesi ECG'ye benziyor? (`db4`, `sym8` dene)
- NLMS'de `mu` (adım büyüklüğü) büyüdükçe ne oluyor? Filtre uzunluğu `M` ne etkiler?

**Hafta sonu çıktısı:** Çalışan `make_dataset.py` ve `baselines.py`.

### Hafta 3: Metrikler, model ve karşılaştırma

**Yapacakların**
1. `src/metrics.py` içine metrikleri yaz (formüller bölüm 6'da).
2. `02_modelleme.ipynb` notebook'unu çalıştır; küçük 1D CNN denoising autoencoder'ı eğit.
3. `src/benchmark.py` yaz: tüm test segmentleri x tüm yöntemler döngüsü, sonuçları `results/results.csv` dosyasına yazsın, yöntem başına ortalama süreyi de kaydetsin.
4. Sonuçları özetle: yöntem x gürültü tipi x SNR seviyesi tablosu, boxplot figürleri.
5. R tepesi tespiti: gürültü giderme öncesi ve sonrası, `neurokit2` ile tespit edilen tepeleri MIT-BIH anotasyonuyla karşılaştır (sensitivity, PPV).
6. `nk.ecg_peaks` için farklı `method` seçeneklerini (`neurokit`, `pantompkins1985`, `hamilton2002`) gürültülü sinyalde karşılaştır. Hangi dedektör gürültüye daha dayanıklı?

**Bakacakların**
- Hangi yöntem hangi gürültü tipinde iyi? `em` gürültüsünde hepsi neden zorlanıyor?
- Kendi yazdığın yöntemler `nk.ecg_clean`'i geçiyor mu? Geçmiyorsa neden, geçiyorsa hangi gürültüde?
- SNR düştükçe (örneğin -6 dB) sıralama değişiyor mu?
- "SNR'ı en çok artıran yöntem" ile "R tepesini en iyi koruyan yöntem" aynı mı? Değilse neden?
- Autoencoder eğitim setindeki kayıtlarda iyi, test kayıtlarında kötü mü? (overfitting)

**Hafta sonu çıktısı:** `results.csv`, figürler, bir sayfalık yorum.

### Hafta 4: Arayüz, README, teslim

**Yapacakların**
1. `app.py` Streamlit uygulaması: kayıt, gürültü tipi, SNR ve yöntem seç; öncesi/sonrası grafik ve metrikler görünsün.
2. `README.md`: kurulum, `make bench` ile tek komutla çalıştırma, klasör yapısı, sonuç tablosunun özeti.
3. Kodu temizle: fonksiyon docstring'leri, gereksiz hücreler silinsin, `requirements.txt`.
4. Son sunum: 10 dakikalık kısa anlatım (ne yaptın, ne buldun, ne zordu).

**Hafta sonu çıktısı:** Teslim edilebilir repo.

---

## 5. Hedef klasör yapısı

```
ecg-denoise-bench/
├── README.md
├── PROJE.md                 (bu dosya)
├── requirements.txt
├── Makefile                 (make data / make bench / make app)
├── data/
│   ├── raw/                 (wfdb indirmeleri, git'e eklenmez)
│   └── processed/           (clean.npy, noisy.npy, noise_ref.npy, manifest.csv)
├── notebooks/
│   ├── 01_veri_hazirlama.ipynb
│   └── 02_modelleme.ipynb
├── src/
│   ├── make_dataset.py
│   ├── baselines.py
│   ├── model.py             (autoencoder)
│   ├── metrics.py
│   └── benchmark.py
├── results/
│   ├── results.csv
│   └── figures/
└── app.py                   (Streamlit)
```

---

## 6. Metrik formülleri (herkes aynı formülü kullansın)

`c` temiz sinyal, `y` gürültü giderilmiş çıktı, `n` gürültülü girdi, `N` örnek sayısı.

- **SNR (dB):** `SNR(c, y) = 10 * log10( sum(c^2) / sum((c - y)^2) )`
- **SNR iyileşmesi:** `SNR_imp = SNR(c, y) - SNR(c, n)`   (asıl karşılaştırma metriği bu)
- **RMSE:** `sqrt( mean((c - y)^2) )`
- **PRD (%):** `100 * sqrt( sum((c - y)^2) / sum(c^2) )`   (yüzde kök ortalama kare fark, ECG literatüründe standart)
- **Korelasyon:** Pearson `r(c, y)`
- **R tepesi:** tespit edilen tepe, anotasyondaki tepeye ±50 ms (18 örnek) içindeyse doğru sayılır.
  - Sensitivity = TP / (TP + FN), PPV = TP / (TP + FP)

---

## 7. Fonksiyon arayüzü (değiştirme)

Her gürültü giderme yöntemi şu imzaya uymalı; benchmark scripti bunlara güveniyor:

```python
def denoise_xxx(x: np.ndarray, fs: int, **kwargs) -> np.ndarray:
    """x: (N,) float32 gürültülü segment. Döndürülen: (N,) aynı uzunlukta temizlenmiş sinyal."""
```

NLMS referans kanala ihtiyaç duyar; onun için `ref` kwarg'ı kullanılır. `denoise_nk` sadece `nk.ecg_clean(x, sampling_rate=fs)` çağırır; hazır kütüphaneyi de aynı tabloya koymak için var.

---

## 8. Okuma ve araştırma listesi

### Zorunlu (Hafta 1)
1. PhysioNet MIT-BIH sayfası ve NSTDB sayfası (bölüm 2'deki linkler). Özellikle NSTDB sayfasındaki "gürültü nasıl eklendi" açıklaması.
2. Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol Mag, 2001. (veri setinin hikayesi, kısa)
3. Moody GB, Muldrow WE, Mark RG. *A noise stress test for arrhythmia detectors.* Computers in Cardiology, 1984. (NSTDB'nin orijinal makalesi)
4. `wfdb` Python dokümantasyonu: https://wfdb.readthedocs.io
5. `NeuroKit2` ECG bölümü: https://neurokit2.readthedocs.io  (özellikle `ecg_clean`, `ecg_peaks`)

### Yöntemler (Hafta 2-3)
6. Chatterjee S, et al. *Review of noise removal techniques in ECG signals.* IET Signal Processing, 2020. (klasik yöntemlerin derli toplu özeti, önce bunu oku)
7. Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Trans Biomed Eng, 1985. (R tepesi tespitinin klasiği)
8. PyWavelets dokümantasyonu, "wavelet denoising" örneği: https://pywavelets.readthedocs.io
9. Xiong P, et al. *ECG signal enhancement based on improved denoising auto-encoder.* Engineering Applications of AI, 2016.
10. Arsene CTC, Hankins R, Yin H. *Deep learning models for denoising ECG signals.* EUSIPCO, 2019.

### İleri okuma (isteğe bağlı, bağlamı görmek için)
11. Li H, et al. *DeScoD-ECG: Deep score-based diffusion model for ECG baseline wander and noise removal.* IEEE JBHI, 2023. (bu benchmark'ın ileride karşılaştıracağı model ailesi)
12. Makowski D, et al. *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behavior Research Methods, 2021.

### Araştıracakların (kısa notlar halinde yaz)
- ECG literatüründe PRD neden RMSE'den daha çok kullanılıyor?
- Adaptif filtrede "referans kanal" gerçek hayatta nereden gelir? (ipucu: ivmeölçer, ikinci elektrot)
- Denoising autoencoder'da girdi normalizasyonu neden önemli? Segment bazlı mı, global mi?
- Neden tren/test ayrımını segment bazında değil **kayıt bazında** yapıyoruz?

---

## 9. Kabul kriterleri

Proje şu şartları sağlıyorsa tamamlanmış sayılır:

- [ ] `git clone` sonrası `pip install -r requirements.txt` ve `make bench` ile sıfırdan sonuç üretiliyor
- [ ] Seed sabit; iki ayrı çalıştırmada `results.csv` aynı çıkıyor
- [ ] `ecg_clean` referansı + üç klasik yöntem + bir autoencoder aynı arayüzle çalışıyor
- [ ] `results.csv` içinde her satırda: yöntem, gürültü tipi, SNR seviyesi, kayıt, segment, tüm metrikler, süre
- [ ] En az iki figür: yöntem x gürültü tipi boxplot, SNR seviyesine göre çizgi grafik
- [ ] R tepesi tespit tablosu (öncesi / sonrası)
- [ ] Streamlit arayüzü çalışıyor
- [ ] README okuyan biri ne yapıldığını ve nasıl çalıştırılacağını anlıyor

## 10. Kapsam dışı

- Diffusion, transformer, Mamba tabanlı modeller (araştırma tarafında ayrıca yapılacak)
- Gerçek zamanlı / gömülü çalışma
- Yeni veri toplama

Bir şey takılırsa yarım gün uğraş, sonra sor. Takılmak normal, iki gün sessiz kalmak değil.
