# ECG Gürültü Giderme Benchmark’ı

Bu projede farklı gürültü türleri ve giriş SNR seviyeleri altında ECG gürültü giderme yöntemlerini ortak bir protokolle karşılaştırmayı hedefliyorum. Dört haftalık planım, veriyi incelemekle başlayıp karşılaştırma sonuçlarını ve tek segment üzerinde çalışan bir Streamlit arayüzünü yayımlamakla tamamlanıyor. Kurulum, kullanım ve kayıtlı sonuçlar depo kılavuzunda yer alıyor. [README](README.md)

## 1. Projenin amacı

Solunum, kas hareketi, elektrotların oynaması ve şebeke paraziti ECG kayıtlarını bozabilir. Bu bozulmalar R tepelerinin tespitini ve atım zamanlarına dayanan kalp hızı değişkenliği (HRV) gibi analizleri zorlaştırır.

Bu çalışmada bant geçiren filtreyi, dalgacık tabanlı filtreyi, adaptif filtreyi ve küçük bir konvolüsyonel gürültü giderme otoenkoderini NeuroKit2’nin `ecg_clean` referansıyla karşılaştırmayı planlıyorum. Yöntemleri aynı test çiftleri üzerinde değerlendirerek hem dalga biçiminin temiz referansa yakınlığını hem de R tepesi tespitindeki değişimi ölçmek istiyorum.

Kurmayı hedeflediğim ortam, benchmark’ı tek komutla çalıştırmalı ve sonuçları tablo ve grafik olarak sunmalı. Streamlit arayüzü, toplu sonuçların yanında tek bir segmenti incelemeyi sağlayacak. Ortak yöntem arayüzü gelecekte diffusion ve transformer gibi modelleri aynı koşullarda karşılaştırmak için de kullanılabilecek.

## 2. Veri seti

Sinyal, anotasyon ve gürültü kayıtlarını PhysioNet üzerinden almayı planlıyorum. İşlenmiş verinin kaynakları, atıfları ve lisans bilgileri veri paketi belgesinde yer alıyor. [Veri paketi açıklaması](data/processed/README%28processed%29.md)

### 2.1 MIT-BIH Arrhythmia Database

- Temiz referans sinyal olarak 360 Hz’de örneklenmiş ve mV cinsinden saklanan ECG kayıtlarını kullanacağım. Veri setinde her biri 30 dakika süren 48 adet iki kanallı kayıt bulunuyor. Kanallar genellikle MLII ve V1 veya V5 derivasyonlarını içeriyor. [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
- Çalışma için seçtiğim kayıtlar `100, 101, 103, 105, 111, 113, 117, 119, 121, 123`. Bu kayıtların ilk kanalı olan MLII’yi kullanacağım.
- Kardiyologların işaretlediği atım konumları ve tipleri arasından atım konumlarını R tepesi tespiti için referans alacağım.

### 2.2 MIT-BIH Noise Stress Test Database

NSTDB, gerçek ortamda kaydedilmiş üç gürültü sinyali sağlıyor. Her kayıt 30 dakika, iki kanal ve 360 Hz örnekleme frekansına sahip. [MIT-BIH Noise Stress Test Database](https://physionet.org/content/nstdb/1.0.0/)

| Kod | Gürültü türü | Özellik |
| --- | --- | --- |
| `bw` | Taban hattı kayması (*baseline wander*) | Solunum ve hareketle ilişkili yavaş kayma. Enerjisi 1 Hz’in altında yoğunlaşır. |
| `ma` | Kas artefaktı (*muscle artifact*) | Kas kasılmalarıyla ilişkili, geniş bantlı ve aralıklı EMG gürültüsü. |
| `em` | Elektrot hareketi (*electrode motion*) | Elektrot hareketinin oluşturduğu, biçimi QRS kompleksine benzeyebilen artefakt. |

Bu gürültüleri belirlediğim SNR seviyelerinde ECG’ye ekleyerek temiz ve gürültülü sinyal çiftleri oluşturacağım.

### 2.3 Veri erişimi

Sinyalleri ve atım anotasyonlarını Python’da `wfdb` ile okuyacağım.

```python
import wfdb

rec = wfdb.rdrecord('100', pn_dir='mitdb')          # ECG sinyali
ann = wfdb.rdann('100', 'atr', pn_dir='mitdb')      # Atım anotasyonları
bw = wfdb.rdrecord('bw', pn_dir='nstdb')           # Gürültü kaydı
```

## 3. İlk hafta için temel kavramlar

Uygulamaya geçmeden önce her kavramı ve bu projedeki karşılığını kısa bir paragrafla özetleyeceğim.

| Kavram | Anlamı | Projedeki kullanımı |
| --- | --- | --- |
| Örnekleme frekansı (`fs`) | Saniyedeki örnek sayısı. Bu çalışmada 360 Hz. | Filtre tasarımı ve zaman aralığını örnek sayısına dönüştürme |
| P–QRS–T dalgaları | Bir ECG atımındaki dalga ve kompleksler. R tepesi genellikle belirgindir. | R tepesini konumlandırma |
| SNR (dB) | Sinyal gücünün gürültü gücüne oranının logaritmik ifadesi | Eklenecek gürültünün seviyesini belirleme |
| Bant geçiren filtre | Belirli bir frekans aralığını geçiren filtre | 0,5–40 Hz bandpass karşılaştırması ve referans filtrelemesini yorumlama |
| Dalgacık dönüşümü | Sinyali farklı ölçeklerde temsil eden dönüşüm | Dalgacık tabanlı gürültü giderme |
| Adaptif filtre (LMS / NLMS) | Katsayılarını referans gürültü kanalına göre güncelleyen filtre | NLMS karşılaştırması |
| Gürültü giderme otoenkoderi | Gürültülü girdiden temiz sinyali tahmin etmeyi öğrenen sinir ağı | Küçük 1D CNN modeli |
| RMSE, PRD, korelasyon | Çıktının temiz referansla uyumunu ölçen metrikler | Yöntemlerin sonuç tablosu |

## 4. Dört haftalık çalışma planı

### 1. hafta — Veriyi tanıma ve ilk referans deneyi

İlk iki–üç günü veri ve gürültü kayıtlarını anlamaya ayıracağım. ECG okuma ve R tepesi tespiti için hazır araçları kullanıp SNR hesabı ve gürültü ekleme adımlarına odaklanacağım.

1. Python ortamını `numpy`, `scipy`, `pandas`, `matplotlib`, `wfdb`, `PyWavelets`, `neurokit2`, `streamlit` ve `torch` ile hazırlamak.
2. Veri hazırlama defterini baştan sona çalıştırmak ve hücrelerin amacını incelemek. Özellikle SNR hesabını ve gürültü ekleme adımlarını takip etmek. [Veri hazırlama notebook’u](notebooks/01_veri_hazirlama.ipynb)
3. `bw`, `ma` ve `em` kayıtlarını ayrı ayrı çizmek. FFT veya Welch spektrumlarıyla enerjilerinin hangi frekanslarda toplandığını ve temiz ECG ile nerede örtüştüklerini not etmek.
4. Temiz sinyale **6 dB** giriş SNR’sinde `ma` gürültüsü eklemek ve temiz sinyalle gürültülü girdiyi üst üste çizmek.
5. `nk.ecg_clean` ile ilk gürültü giderme deneyini yapmak ve SNR iyileşmesini hesaplamak. Bu değer sonraki yöntemler için karşılaştırma referansı olacak.

Kaynak koddan varsayılan `ecg_clean` yönteminin filtrelerini ve kesim frekanslarını inceleyeceğim. MIT-BIH atım sembollerini, örneğin normal atım için `N` ve erken ventriküler atım için `V` kodlarını, kısa notlarla özetleyeceğim.

**Hafta çıktısı** Sinyal ve spektrum grafikleri, kısa gözlem notları ve ilk `ecg_clean` SNR iyileşmesi değerleri.

### 2. hafta — Veri üretimi ve klasik yöntemler

Veri hazırlama adımını yeniden çalıştırılabilir bir betiğe taşımayı ve dört referans yöntemi aynı segment üzerinde karşılaştırmayı hedefliyorum.

1. Notebook’taki veri oluşturma akışını `src/make_dataset.py` dosyasına taşımak. ECG kayıtlarını 10 saniyelik pencerelere ayırmak ve her pencereyi üç gürültü türü ile dört SNR seviyesinde (−6, 0, 6 ve 12 dB) eşlemek. Sabit bir rastgelelik tohumu kullanmak ve işlenmiş veri paketi için `.npy` dizilerini ve `manifest.csv` dosyasını hazırlamak. Benchmark’ın doğrulanmış veri paketi `data/processed/` altında yer alacak.
2. Dört yöntemi `src/baselines.py` içinde ortak girdi ve çıktı yapısıyla hazırlamak.

   ```python
   def denoise_nk(x, fs): ...          # NeuroKit2 referans yöntemi
   def denoise_bandpass(x, fs): ...
   def denoise_wavelet(x, fs): ...
   def denoise_nlms(x, fs, ref): ...
   ```

3. Dört yöntemi aynı segment üzerinde çalıştırmak ve gürültü giderme öncesi ve sonrası sinyalleri grafikle karşılaştırmak.

**Filtre ayarları**

- 0,5 ve 40 Hz kesimlerinin etkisi. Alt kesimi 0,05 Hz’ye veya üst kesimi 100 Hz’ye değiştirdiğimde sinyalde ne değişiyor?
- `filtfilt` ile `lfilter` arasındaki fark. Tek yönlü filtrelemenin faz gecikmesi grafikte nasıl görünüyor?
- `db4` ve `sym8` gibi dalgacık aileleri ECG yapısını ne ölçüde koruyor?
- NLMS adım büyüklüğü `mu` ve filtre uzunluğu `M` çıktıyı nasıl etkiliyor?

**Hafta çıktısı** Çalışan `make_dataset.py` ve `baselines.py` dosyaları ile tek segment karşılaştırma grafikleri.

### 3. hafta — Model, metrikler ve yöntem karşılaştırması

Bu aşamada gürültü giderme yöntemlerini ortak ölçütlerle çalıştırıp dalga biçimi ve atım tespiti sonuçlarını birlikte yorumlayacağım.

1. Bölüm 6’daki formülleri `src/metrics.py` dosyasında ortak metrikler olarak uygulamak.
2. Modelleme defterinde küçük bir 1D CNN gürültü giderme otoenkoderi eğitmek. [Modelleme notebook’u](notebooks/02_modelleme.ipynb)
3. `src/benchmark.py` ile her yöntemi tüm test çiftlerinde çalıştırmak. Çift düzeyindeki ölçümleri `results/results.csv` dosyasına yazmak ve yöntem başına ortalama süreyi kaydetmek.
4. Sonuçları yöntem, gürültü türü ve giriş SNR seviyesine göre özetlemek ve dağılımları kutu grafikleriyle göstermek.
5. Gürültü giderme öncesinde ve sonrasında `neurokit2` ile bulunan R tepelerini MIT-BIH anotasyonlarıyla karşılaştırmak. Duyarlılık ve PPV değerlerini raporlamak.
6. Aynı gürültülü segmentlerde `nk.ecg_peaks` için `neurokit`, `pantompkins1985` ve `hamilton2002` seçeneklerini karşılaştırmak. Her dedektörün gürültüye duyarlılığını değerlendirmek.

**Sonuçların yorumu**

- Hangi yöntem hangi gürültü türünde öne çıkıyor? Elektrot hareketi artefaktını ayırmayı hangi özellikler zorlaştırıyor?
- Yöntemler hangi koşullarda `nk.ecg_clean` referansını geçiyor? Referansın önde olduğu koşullarda sonuçlar nasıl açıklanabilir?
- Giriş SNR’si düştüğünde, özellikle −6 dB’de, yöntem sıralaması değişiyor mu?
- SNR iyileşmesinde öne çıkan yöntem R tepesi tespitinde de öne çıkıyor mu? İki ölçüm arasında hangi farklar var?
- Otoenkoderin eğitim ve test kayıtlarındaki performansı ne kadar ayrışıyor? Bu fark aşırı uyum açısından nasıl yorumlanabilir?

**Hafta çıktısı** `results.csv`, karşılaştırma grafikleri ve bir sayfalık sonuç değerlendirmesi.

### 4. hafta — Streamlit arayüzü ve yayın hazırlığı

Son hafta benchmark’ın kurulup çalıştırılabilmesine, tek segmentin incelenebilmesine ve deponun kendi başına anlaşılabilmesine odaklanacağım.

1. `app.py` ile kayıt, gürültü türü, giriş SNR’si ve yöntem seçilebilen bir Streamlit arayüzü hazırlamak. Gürültü giderme öncesi ve sonrası sinyalleri metriklerle birlikte göstermek.
2. `README.md` içinde kurulum adımlarını, `make bench` ile tek komutla çalıştırmayı, klasör yapısını ve ana sonuçları belgelemek.
3. Fonksiyonların docstring’lerini gözden geçirmek, gereksiz notebook hücrelerini kaldırmak ve `requirements.txt` dosyasını düzenlemek.
4. Yöntemleri, bulguları ve uygulama sırasında karşılaştığım zorlukları anlatan 10 dakikalık bir sunum hazırlamak.

**Hafta çıktısı** Kurulum ve kullanım adımları belgelenmiş, GitHub’da paylaşılabilir bir depo.

## 5. Hedef klasör yapısı

Bu ağaç, ilk sürüm için belirlediğim çekirdek yapıyı gösteriyor. Yayın kopyasındaki güncel dosya listesi ve kullanım adımları depo kılavuzunda yer alır. [README](README.md)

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

## 6. Metrik formülleri

Hesaplamalarda `c` temiz referansı, `y` gürültü giderilmiş çıktıyı, `n` gürültülü girdiyi ve `N` örnek sayısını ifade eder. Ana karşılaştırma ölçütü SNR iyileşmesidir.

| Metrik | Formül |
| --- | --- |
| SNR (dB) | `SNR(c, y) = 10 * log10( sum(c^2) / sum((c - y)^2) )` |
| SNR iyileşmesi | `SNR_imp = SNR(c, y) - SNR(c, n)` |
| RMSE | `sqrt( mean((c - y)^2) )` |
| Yüzde kök ortalama kare farkı (PRD, %) | `100 * sqrt( sum((c - y)^2) / sum(c^2) )` |
| Pearson korelasyonu | `r(c, y)` |

R tepesi değerlendirmesinde tespit edilen tepeyi referans anotasyonla ±50 ms (360 Hz’de 18 örnek) toleransla eşleştireceğim. Duyarlılık (*sensitivity*) `TP / (TP + FN)`, pozitif öngörü değeri (PPV) ise `TP / (TP + FP)` olarak hesaplanacak.

## 7. Ortak fonksiyon arayüzü

Benchmark’ın bütün yöntemleri aynı şekilde çağırabilmesi için şu arayüzü kullanacağım.

```python
def denoise_xxx(x: np.ndarray, fs: int, **kwargs) -> np.ndarray:
    """(N,) biçimindeki float32 girdiden aynı uzunlukta temizlenmiş sinyal döndürür."""
```

NLMS, eşleşen gürültü referansını `ref` anahtar kelime argümanıyla alır. Referans yöntem `denoise_nk`, `nk.ecg_clean(x, sampling_rate=fs)` çağrısını ortak arayüze bağlar.

## 8. Okuma ve araştırma listesi

### İlk hafta — Veri ve araçlar

1. MIT-BIH ve NSTDB veri setlerinin açıklamaları. NSTDB’deki gürültü ekleme protokolüne odaklanacağım. [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) · [NSTDB](https://physionet.org/content/nstdb/1.0.0/)
2. Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol Mag, 2001.
3. Moody GB, Muldrow WE, Mark RG. *A noise stress test for arrhythmia detectors.* Computers in Cardiology, 1984.
4. Sinyalleri ve anotasyonları okumak için [WFDB Python dokümantasyonu](https://wfdb.readthedocs.io/).
5. `ecg_clean` ve `ecg_peaks` için [NeuroKit2 dokümantasyonu](https://neurokit2.readthedocs.io/).

### İkinci ve üçüncü hafta — Yöntemler

6. Chatterjee S, et al. *Review of noise removal techniques in ECG signals.* IET Signal Processing, 2020. Klasik yöntemlere genel bakış için başlangıç kaynağım.
7. Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Trans Biomed Eng, 1985.
8. Dalgacık tabanlı gürültü giderme örnekleri için [PyWavelets dokümantasyonu](https://pywavelets.readthedocs.io/).
9. Xiong P, et al. *ECG signal enhancement based on improved denoising auto-encoder.* Engineering Applications of AI, 2016.
10. Arsene CTC, Hankins R, Yin H. *Deep learning models for denoising ECG signals.* EUSIPCO, 2019.

### İleri okuma

11. Li H, et al. *DeScoD-ECG: Deep score-based diffusion model for ECG baseline wander and noise removal.* IEEE JBHI, 2023. Gelecekte karşılaştırılabilecek model ailelerinden biri.
12. Makowski D, et al. *NeuroKit2: A Python toolbox for neurophysiological signal processing.* Behavior Research Methods, 2021.

### Araştırma notları için sorular

- ECG literatüründe PRD’nin RMSE’ye göre daha sık tercih edilmesinin nedeni ne?
- Adaptif filtre için referans kanal pratikte nasıl elde edilebilir? İvmeölçer veya ikinci elektrot hangi durumlarda kullanılabilir?
- Otoenkoder girdisinde normalizasyon neyi değiştiriyor? Segment bazlı ve genel normalizasyonun etkileri nasıl karşılaştırılabilir?
- Eğitim ve test ayrımını ECG kaydı bazında yapmak, segment bazında ayırmaya göre hangi veri kaçağı riskini azaltıyor?

## 9. Başarı ölçütleri

- Temiz bir `git clone` sonrasında `pip install -r requirements.txt` ve `make bench` adımlarıyla benchmark sonuçları yeniden hesaplanabiliyor.
- Sabit seed ile aynı veri, model ve ortam kullanıldığında iki bağımsız benchmark koşusunda yöntem ve test çifti eşleşmeleri ile metrik değerleri tekrarlanabiliyor. Çalışma süreleri her koşuda ölçülüyor.
- `ecg_clean` referansı, üç klasik filtre ve otoenkoder ortak arayüzle çalışıyor.
- `results.csv` her satırda yöntemi, gürültü türünü, SNR seviyesini, kaydı, segmenti, dalga biçimi metriklerini ve çalışma süresini içeriyor.
- Sonuçlar en az iki grafikle sunuluyor. Kutu grafiği yöntemleri gürültü türüne göre, çizgi grafiği ise giriş SNR seviyesine göre karşılaştırıyor.
- R tepesi tespit tablosu, gürültü giderme öncesi ve sonrası sonuçları gösteriyor.
- Streamlit arayüzünden tek bir segmentin sinyalleri ve metrikleri incelenebiliyor.
- README, projenin amacını ve çalıştırma adımlarını projeye ilk kez bakan bir okuyucuya açıklıyor.

## 10. Kapsam dışı

- Diffusion, transformer ve Mamba tabanlı yöntemlerin uygulanması
- Gerçek zamanlı veya gömülü sistemlerde çalışma
- Yeni veri toplama
