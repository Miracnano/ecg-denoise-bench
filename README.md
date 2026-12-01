**Türkçe** · [English](README.en.md)

# ECG gürültü giderme benchmark'ı

MIT-BIH Arrhythmia Database ECG kayıtlarına NSTDB gürültülerini kontrollü SNR
seviyelerinde ekleyerek dört klasik yöntemi ve küçük bir 1D CNN denoising
autoencoder'ı (ConvDAE) karşılaştırıyoruz. Ana ölçüt **SNR iyileşmesi**;
RMSE, PRD, Pearson korelasyonu ve anotasyonlara göre R tepesi tespiti de inceleniyor.
Streamlit arayüzü seçilen gerçek segmentte öncesi/sonrası inceleme sağlıyor.

[Proje planı](PROJE.md) başlangıçtaki hedef klasör yapısını ve teslim kriterlerini içerir.
Hafta 3 yorum raporu [PDF](results/reports/hafta3_yorum_raporu.pdf) ve
[Word](results/reports/hafta3_yorum_raporu.docx) biçimlerinde bulunur.
ECG ve gürültü verileri PhysioNet'in MIT-BIH ve NSTDB kayıtlarından
[ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) kapsamında
türetildi. Kaynaklar ve atıflar [veri paketinin açıklamasında](data/processed/README%28processed%29.md) yer alır.

## Kurulum

Referans ortam **Windows x64, Python 3.13.9, CPU**. Python 3.13 kullanılması
önerilir; diğer işletim sistemlerinde uçtan uca doğrulama yapılmadı.
`requirements.txt` projede doğrudan kullanılan bilimsel Python, Streamlit ve
notebook paketlerini mevcut ortamın sürümleriyle sabitler; tüm dolaylı
bağımlılıkların kilit dosyası değildir. CPU PyTorch paketi
[resmî PyTorch dizininden](https://download.pytorch.org/whl/cpu/torch/) alınır.

Proje kökünde etkin Python sürümünü `python --version` ile doğrulayın.
Python 3.13 ile Windows'ta yalıtılmış bir ortam oluşturmak için aşağıdaki
komutlar kullanılabilir. Windows’ta uzun yol desteği kapalıysa PyTorch kurulumu
için projeyi kısa bir dizin yolunda tutun. `make` kurulumu için bir sonraki
bölüme bakın.

```powershell
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
make bench PYTHON=.venv/Scripts/python.exe BENCH_OUT=results/deneme/results.csv
make app PYTHON=.venv/Scripts/python.exe
```

Bu sanal ortam etkinleştirilmediyse sonraki Make komutlarına da `PYTHON=.venv/Scripts/python.exe` ekleyin. Doğrudan Python ve Jupyter komutlarında `python` yerine `.venv/Scripts/python.exe` kullanılabilir.

Conda kullanılıyorsa yeni bir ortam şu şekilde hazırlanabilir.

```powershell
conda create -n ecg-denoise python=3.13 pip -y
conda activate ecg-denoise
python -m pip install -r requirements.txt
```

Bağımlılıklar mevcut Anaconda ortamında kuruluysa o ortam kullanılabilir.
VS Code veya Jupyter'da terminalle aynı Python ortamına ait kernel seçilir.
Notebook'lar `python -m jupyterlab` ile açılabilir. Defterlerde Python 3
kernel'ini seçin. Veri hazırlama defteri gözlem amaçlı çıktıları
`data/processed_notebook/` altına kaydeder. Doğrulanmış benchmark verisi için
`src.make_dataset` kullanılır.

### GNU Make

`make`, Python paketlerinden ayrı bir komut satırı aracıdır. Windows'ta varsayılan
olarak gelmez. [GNU Make Windows paketi](https://sourceforge.net/projects/ezwinports/files/make-4.4.1-without-guile-w32-bin.zip/download)
arşivini açıp içindeki `bin` klasörünü PATH'e ekle; terminali yeniden aç ve
`make --version` ile kontrol et. Arşivin diğer klasörlerini de koru.
[Scoop](https://scoop.sh/) zaten kuruluysa alternatif olarak `scoop install make`
kullanılabilir ([paket tanımı](https://github.com/ScoopInstaller/Main/blob/master/bucket/make.json)).
Linux/macOS'ta da GNU Make ve etkin Python ortamı gerekir.
`Makefile` bulunamadı hatasında önce proje kökünde olduğunu kontrol et;
dosyayı açıkça seçmek için `make -f Makefile bench` kullanılabilir.

### Gerekli veri ve model dosyaları

Varsayılan beş yöntemli benchmark şu hazır dosyaları bekler:

```text
data/processed/clean.npy
data/processed/noisy.npy
data/processed/noise_ref.npy
data/processed/rpeaks.json
data/processed/manifest.csv
data/processed/meta.json
results/dae.pt
results/dae_training_meta.json
```

Teslim kopyası bu sekiz dosyayı içerir. İşlenmiş verinin altı dosyası ve bu veri
kümesiyle eğitilmiş modelin ağırlık ve metadata dosyaları birlikte taşınmalıdır.
Git, doğrulama özetlerinin eşleşmesi için veri ve sonuç dosyalarının satır
sonlarını dönüştürmez.
Yükleyici SHA-256 özetlerini, veri kimliğini, dizi şekillerini, kayıt ayrımını
ve modelin veri kümesiyle eşleşmesini denetler. Uyumsuzlukta işlem durur.

Veri/model olmadan sıfırdan başlamak için, açıkça yeni bir deney olarak:

1. İnternet erişimiyle `make data` çalıştır. Varsayılan çıktı
   `data/processed_candidate/` olur. Bu hedef mevcut `data/processed/`
   dosyalarının ayrı kalmasını sağlar. Çıktı klasöründeki aynı adlı dosyalar
   yeniden yazılabilir. Benchmark'ın doğrulama bilgilerini `src.make_dataset`
   ekler. Veri kaynakları
   [MIT-BIH](https://physionet.org/content/mitdb/1.0.0/) ve
   [NSTDB](https://physionet.org/content/nstdb/1.0.0/).
2. Yeni veri kümesini kullanmaya karar verirsen eski veri/model/sonuçları ayrı
   bir yerde sakla ve altı veri dosyasını birlikte `data/processed/` konumuna al.
3. `notebooks/02_modelleme.ipynb` dosyasını temiz kernel ile açıp ilk hücreden
   **5. Model 5** bölümünün sonuna kadar sırayla çalıştır. Önceki bölümler eğitim
   hücresinin kullandığı grafik yardımcılarını da tanımlar. Eğitim 15 epoch sürer;
   `dae.pt`, `dae_training_meta.json` ve eğitim geçmişini yeniden kaydeder.
4. Ardından `make bench` çalıştır. Önceki README sayıları yeni deneyin sonuçları
   için geçerli kabul edilmez.

Veri üretimi ve eğitim otomatik benchmark önkoşulu değildir. `make data`,
`src/make_dataset.py` içindeki mevcut protokolü kullanır; E02 olarak tartışılan
gürültü başlangıç sınırı değişikliği uygulanmamıştır
(`last_noise_start_inclusive=false`). Yeni üretimde `meta.json` ortam bilgileri
veya `manifest.csv` dosyasındaki satır sonları ya da ondalık gösterim
değişirse sinyal dizileri aynı kalsa bile dosya kimliği değişebilir. Hazır
checkpoint, eğitim sırasında kaydedilen veri paketinin özetlerini gerektirir.

## Tek komutla benchmark

Proje kökünde, kurulum ve hazır dosyalar tamamlandıktan sonra:

```powershell
make bench
```

Komut, `python -B -m src.benchmark` girişini kullanır; **aynı 720 test çiftinde
beş yöntemi** değerlendirir ve 3.600 satır üretir. Veriyi yeniden üretmez ve
autoencoder eğitmez. Aynı hedefteki mevcut benchmark dosyalarını yeniler:

| Çıktı | İçerik |
| --- | --- |
| `results/results.csv` | Yöntem, çift/temiz segment kimliği, kayıt, segment, split, gürültü, SNR, süre ve waveform metrikleri |
| `results/timing_summary.csv` | Yöntem başına çift sayısı, ortalama/medyan/toplam süre |
| `results/metric_validity.csv` | Sonlu değer, NaN ve inf sayıları |
| `results/benchmark_meta.json` | Veri/model kimlikleri, hash'ler, sürümler, parametreler ve süre ölçüm politikası |
| `results/summary_method_noise_snr.csv` | Yöntem × gürültü tipi × SNR özeti; 60 koşul, her koşulda 60 çift |
| `results/figures/boxplot_method_noise.png` | Yöntem/gürültü tipine göre SNR iyileşmesi dağılımları |
| `results/figures/line_method_snr.png` | Giriş SNR'ına göre ortalama SNR iyileşmesi |

Modelleme defterinin 6. bölümü aynı benchmark ve kayıt yordamını kullanır.
Depo içindeki her koşuda ana tablonun adı `results.csv` olmalıdır. Özetler,
figürler ve metadata aynı klasördeki koşuya aittir. Her yeni deney için ayrı
bir klasör kullanılır.

Farklı bir Python yorumlayıcısı seçmek için `PYTHON`, çıktıyı başka bir klasöre
almak için `BENCH_OUT` verilebilir. Örnekteki Python yolu kuruluma göre değiştirilir.

```powershell
make bench PYTHON="C:/path/to/python.exe" BENCH_OUT=results/deneme/results.csv
```

Bu örnek bütün benchmark çıktılarını `results/deneme/` altına yazar. Model yoksa
yalnız klasik yöntemler ayrı bir sonuç klasöründe çalıştırılabilir:

```powershell
make bench BENCH_OUT=results/klasik/results.csv BENCH_ARGS="--methods ecg_clean,bandpass,wavelet,nlms"
```

Kayıtlı bir benchmark’ın özetini ve iki grafiğini tekrar üretmek için
`python -m src.summarize --results results/klasik/results.csv` çalıştır.
Çıktılar varsayılan olarak girdi CSV’sinin klasörüne, bu örnekte `results/klasik/`
altına yazılır. `--out-dir` ile ayrı bir hedef seçilebilir. Ana `results/`
klasörü yalnızca `results/results.csv` için kullanılabilir. Argümansız
`python -m src.summarize` bu ana koşuyu özetler.

Make kullanmadan aynı ana akış: `python -B -m src.benchmark`.
Diğer seçenekler: `python -B -m src.benchmark --help`.

## Streamlit ile inceleme

```powershell
make app
```

Arayüz [http://127.0.0.1:8501](http://127.0.0.1:8501) adresinde açılır. Make
kullanılmıyorsa proje kökünde, bağımlılıkların kurulu olduğu etkin Python
ortamıyla şu komut çalıştırılabilir.

```powershell
python -B -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Train/test, kayıt, segment, gürültü tipi, SNR ve yöntem seçilebilir. Grafikler
temiz hedefi, gürültülü girdiyi ve çıktıyı gösterir; SNR, SNR iyileşmesi, RMSE,
PRD ve korelasyon aynı segment üzerinde hesaplanır. İsteğe bağlı R tepesi
incelemesi giriş/çıkış için Sensitivity, PPV, TP/FP/FN ve tespit işaretlerini
gösterir. Grafikte yakınlaştırma metriklerin hesaplandığı 10 saniyeyi değiştirmez.

Uygulama mevcut veriyi/modeli salt okunur kullanır; eğitim veya sonuç CSV kaydı
yapmaz. Eksik DAE modeli klasik yöntemlerle incelemeyi engellemez.
Sunucu terminali açık kalmalı; `Ctrl+C` sunucuyu durdurur. Bilgisayar yeniden
açıldığında komutu tekrar çalıştır. Bağlantı reddediliyorsa sunucunun çalıştığını
ve portu kontrol et. `127.0.0.1` ayarı erişimi bu bilgisayarla sınırlar.

## Veri ve değerlendirme protokolü

| Özellik | Mevcut deney |
| --- | --- |
| Örnekleme / pencere | 360 Hz / 10 saniye (3.600 örnek) |
| Seed / temiz segment / çift | 42 / 200 / 2.400 |
| Train | 100, 101, 103, 105, 111, 113, 117; 140 temiz segment, 1.680 çift |
| Test | 119, 121, 123; 60 temiz segment, 720 çift |
| Gürültüler | BW: taban kayması; MA: kas artefaktı; EM: elektrot hareketi |
| Giriş SNR seviyeleri | −6, 0, 6, 12 dB |
| ECG / referans | MIT-BIH ilk kanal MLII; NLMS için NSTDB ikinci gürültü kanalı |
| ConvDAE | CPU, 15 epoch, Adam, batch 64; sabit son epoch, validation ile seçim yok |

Her kaydın ilk 20 ardışık penceresi kullanılır. Ayrım **ECG kaydı bazındadır**;
aynı temiz pencerenin 12 gürültü/SNR çifti aynı split'te kalır. Temiz sinyal ve
gürültü pencereleri ortalamadan arındırılır. DAE normalizasyonu yalnız gürültülü
girdinin pencere ortalama/std değerlerini kullanır.

Metrikler `src/metrics.py` içindeki ortak formüllerdir. Ana ölçüt
`SNR_imp = SNR(temiz, çıktı) − SNR(temiz, gürültülü)`; negatif değer temiz
hedefe göre bozulmanın arttığını gösterir. PRD yüzde cinsindedir. R tepesi
eşleştirmesi bire birdir, tolerans **±18 örnek (±50 ms)**, varsayılan kenar
kırpma sıfırdır. Sensitivity `TP/(TP+FN)`, PPV `TP/(TP+FP)`;
payda sıfırsa değer tanımsızdır.

NSTDB gürültü kaynakları train/test arasında ayrılmadı; gürültü pencereleri
örtüşebilir. Dolayısıyla bu deney bağımsız ECG kayıtlarına genellemeyi ölçer;
tamamen bağımsız gürültü kaynaklarına genelleme iddiası taşımaz. Yalnız üç test
kaydı bulunduğundan 720 çifti bağımsız hasta örneklemi gibi yorumlama.

### Gürültü pencerelerinin örtüşmesi

`python -m src.audit_noise_overlap` her test penceresini aynı NSTDB kaydındaki eğitim pencereleriyle karşılaştırır. Tabloda her test penceresi en uzun tekil kesişimine göre eşik başına bir kez sayılır.

| Tek bir eğitim penceresiyle ortak örnek | BW (240) | MA (240) | EM (240) | Toplam (720) |
| --- | ---: | ---: | ---: | ---: |
| En az bir | 240 | 234 | 239 | 713 |
| En az 1.800 (5 sn) | 228 | 216 | 225 | 669 |

EM için eğitimdeki 8 ve testteki 2348 numaralı çiftler, 3.600 ham gürültü örneğinin 3.599’unu paylaşır. Testteki üç ECG kaydı eğitimde görülmemiştir. Örtüşme tek başına DAE’nin gürültüyü ezberlediğini göstermez. Görülmemiş gürültü zaman aralıklarına genellemeyi sınamak için ayrı bir deney gerekir. Bu deneyde önce ayrık zaman blokları belirlenmeli, her pencere bütünüyle kendi bloğundan seçilmeli ve DAE yeni eğitim verisiyle eğitilmelidir. Model seçiminde kullanılan doğrulama verisi nihai testten ayrı tutulmalıdır.

Her SNR düzeyinde yeni bir gürültü parçası çekilir. Tek bir ECG segmentinin dört sonucu hem gürültü şiddetini hem de seçilen parçayı yansıtır. Veri hazırlama notebook’unun 4. bölümündeki kontrollü örnekte ise aynı MA parçası dört katsayıyla ölçeklenir.

## Teslimdeki kayıtlı sonuçların özeti

Aşağıdaki değerler kaydedilmiş `results/results.csv` ve `timing_summary.csv`
üzerindendir. Bu dosyalar kaydedildikleri çalıştırmaların verisi, modeli ve
kayıt bilgileriyle birlikte teslim edilir. Arşiv metaverisindeki yerel
yollar kayıt noktasını belirtir. Yeni çalışma kopyasında dosyalar proje
köküne göre çözülür.

Gürültü analizi 27 Ekim 2026'daki ayrı bir koşuya aittir.
[Özgün rapor](results/reports/noise_type_analysis.2026-10-27.md), iki gürültü tablosu ve spektrum grafiği
[analiz metaverisindeki](results/noise_analysis_meta.json) `output_sha256` özetleriyle doğrulanabilir.
Yayıma hazırlanan [Türkçe](results/noise_type_analysis.md) ve [İngilizce](results/noise_type_analysis.en.md)
metinlerin özetleri `published_report_sha256` alanındadır. Metaverideki `results_sha256`
özgün koşunun girdi CSV’sini tanımlar. Özgün girdi CSV’si depoda bulunmuyor. Altı dosyanın doğrulanması mümkün, ancak tarihsel analiz bu depodaki girdilerden birebir yeniden üretilemiyor. Depodaki ana benchmark CSV’si başka bir koşuya aittir.

Her gürültü sütunu dört SNR düzeyindeki 240 çiftin ortalama
**SNR iyileşmesidir (dB; yüksek daha iyi)**. Süre tek 10 saniyelik segment içindir.

| Yöntem | BW | MA | EM | Ortalama süre (ms) |
| --- | ---: | ---: | ---: | ---: |
| `ecg_clean` | 5,38 | 2,90 | −0,02 | 3,29 |
| `bandpass` | **7,22** | 2,98 | 0,53 | 3,10 |
| `wavelet` | 4,11 | 1,74 | 0,27 | 1,39 |
| `nlms` | 0,27 | −1,63 | −2,43 | 48,34 |
| `dae` | 3,79 | **3,72** | **2,99** | 6,05 |

BW'de bandpass, MA/EM'de DAE ortalamada önde. EM'nin temiz ECG ile spektral
örtüşmesi ayırmayı zorlaştırıyor; bu gözlem yöntemlerin neden zorlandığını
destekler, tek başına nedensel kanıt değildir. SNR seviyesine göre sıralama da
değişir: örneğin MA'da 12/6 dB'de bandpass, 0/−6 dB'de DAE öndedir.
NLMS bu referans kanalı ve parametrelerle özellikle MA/EM'de zayıftır.

Tüm koşullar birlikte değerlendirildiğinde ortalama SNR iyileşmesinde bandpass
(3,58 dB) ile DAE (3,50 dB) yakınken, toplam TP/FP/FN üzerinden R tepesi
Sensitivity/PPV değerleri DAE'de **%95,35 / %89,88**, bandpass'te
**%91,97 / %84,65**'tir. Dalga şekli hatası ile atım tespiti aynı başarı ölçütü
değildir. ±50 ms içinde eşleşme, HRV için zamanlama doğruluğunu ayrıca kanıtlamaz.

DAE'nin train→test ortalama SNR iyileşmesi 5,48→3,50 dB azalır.
Bu genelleme farkıdır; validation bulunmaması, kayıtların azlığı ve kayıt
farklılıkları nedeniyle tek başına kesin overfitting tanısı değildir.
Geniş yorumlar notebook 9.1–9.6 ve Hafta 3 raporundadır.

## R tepesi çıktıları ve notebook akışı

- `02_modelleme.ipynb` bölüm **8**, gürültülü/temizlenmiş sinyallerde
  `nk.ecg_peaks(method="neurokit", correct_artifacts=False)` ile MIT-BIH
  anotasyonlarını karşılaştırır; `rpeak_pairs.csv` ve `rpeak_results.csv` yazar.
- Bölüm **8b** ve `python -B -m src.compare_detectors`, yalnız gürültülü test
  sinyallerinde `neurokit`, `pantompkins1985`, `hamilton2002` karşılaştırmasıdır;
  `detector_*.csv`, `detector_meta.json` ve `figures/detector_comparison.png` üretir.
- **`make bench` bu R tepesi dosyalarını yenilemez.** Model, veri veya yöntem
  değiştiğinde eski R tepesi tablolarını yeni benchmark ile birlikte güncel
  sonuç gibi kullanma; notebook'un ilgili hesaplarını da yeniden çalıştır.
- Notebook **Run All**, DAE'yi yeniden eğitir ve ilerleyen sonuçları yeniden
  kaydeder. Yalnız grafik incelemek için kayıtlı çıktıları açabilir veya
  Streamlit'i kullanabilirsin. Tek hücre çalıştırırken önce ihtiyaç duyduğu
  hazırlık hücrelerini çalıştır; bölüm 8, bölüm 6'nın bellekte tuttuğu çıktılara
  ihtiyaç duyar. Ayrıntılı analizler 9. bölümde, alıştırmalar sonda yer alır.

## Klasör yapısı

Aşağıdaki ağaç güncel uygulamanın başlıca kod, inceleme ve sonuç dosyalarını gösterir.
`PROJE.md` başlangıç planıdır. Örneğin `src/summarize.py` benchmark özetleri
için, `src/compare_detectors.py` modelleme defterinin 8b bölümü için kullanılır.

```text
ecg-denoise-bench/
├── README.md
├── PROJE.md                    # Proje planı ve hedef klasör yapısı
├── requirements.txt
├── Makefile
├── .gitignore                  # Geçici dosyalar ve yerel deney çıktıları
├── .gitattributes              # Hash doğrulaması için veri ve sonuç dosyaları
├── app.py                      # Salt okunur Streamlit incelemesi
├── data/
│   ├── raw/                    # Ham veri için ayrılan alan
│   └── processed/              # Altı doğrulanmış dosya ve veri kaynakları
├── notebooks/
│   ├── 01_veri_hazirlama.ipynb
│   ├── hafta2_baseline_inceleme.ipynb
│   ├── 02_modelleme.ipynb       # Eğitim, benchmark, R tepesi ve yorumlar
│   └── 03_alistirmalar.ipynb    # Alıştırmalar ve ayrı deneyler
├── src/
│   ├── make_dataset.py
│   ├── baselines.py
│   ├── metrics.py
│   ├── model.py                # ConvDAE mimarisi ve checkpoint çıkarımı
│   ├── benchmark.py            # Ortak hesaplama/kayıt akışı
│   ├── summarize.py
│   └── compare_detectors.py
├── tests/                      # unittest: metrik/protokol/entegrasyon kontrolleri
└── results/
    ├── dae.pt
    ├── dae_training_meta.json
    ├── dae_training_history.csv
    ├── results.csv
    ├── timing_summary.csv
    ├── metric_validity.csv
    ├── benchmark_meta.json
    ├── summary_method_noise_snr.csv
    ├── rpeak_pairs.csv
    ├── rpeak_results.csv
    ├── detector_*.csv
    ├── detector_meta.json
    ├── noise_type_analysis.md  # Gürültü türüne göre deney yorumu
    ├── figures/
    └── reports/                # Hafta 3 yorum raporu: DOCX ve PDF
```

PhysioNet veri atıfları ve ODC-By 1.0 koşulları veri kaynaklarına aittir. Proje kodu için ayrı bir yazılım lisansı belirtilmemiştir.

## Doğrulama ve tekrarlanabilirlik

Kısmi yöntem seçimi ayrı bir `--out` gerektirir. Ana sonuç yolunun açıkça verilmesi de bu kuralı değiştirmez. Hem `make data` hem `python -m src.make_dataset` varsayılan olarak `data/processed_candidate` klasörüne yazar. Yayımlanmış paketi değiştirmek için `--out data/processed` ve `--replace-published` birlikte verilmelidir.

DOCX/PDF raporları kaydedildikleri koşunun yorumudur. Bağımsız bir Linux tekrarında Hamilton için toplam TP/FP/FN arşivle eşleşirken 35 çiftin sayımları farklı çıkmıştır. Fark 12 koşulun 10’unda görülmüş, koşul düzeyindeki en büyük PPV farkı yaklaşık 1,43 yüzde puanı olmuştur. Yeni dedektör koşuları işletim sistemini, mimariyi ve sayısal paket sürümlerini kaydeder. Farkın nedeni doğrulanmamıştır.

```powershell
make test
```

Make olmadan: `python -B -m unittest discover -s tests -v`.
Testler formülleri, eşleştirmeyi, veri/model bağını, notebook entegrasyonunu ve
Streamlit seçimlerini denetler. Gerçek veriyle entegrasyon testleri yukarıdaki
hazır artefaktları gerektirir.

Veri iki bağımsız üretimde altı çıktı dosyası düzeyinde birebir doğrulandı.
Seed ve deterministik CPU ayarları mevcut protokolün parçasıdır; farklı
ortam/sürümlerde aynı sayısal sonuç için ayrıca doğrulama gerekir.
Yöntem süresi, bir ısınma çağrısından sonra tek segment çağrısında ölçülür;
veri/model yükleme, girdi kopyalama ve metrik hesaplama hariçtir.
**`time_ms` değiştiği için iki benchmark koşusunun `results.csv` dosyasının
bayt düzeyinde aynı olması beklenmez.** Süre dışındaki metrikler aynı veri,
checkpoint ve ortamda karşılaştırılmalıdır.

İlk proje tanımında sonuçların sıfırdan üretilebilmesi hedefleniyordu.
[Güncel yayın planında](PROJE.md) tek komutla tekrarlanan adım, hazır veri ve
checkpoint ile dalga şekli benchmark’ının yeniden hesaplanmasıdır. PhysioNet’teki
ham kayıtlardan veri çiftlerini üretme, modeli eğitme ve R-tepesi tablolarını
oluşturma adımları ayrı çalıştırılır.

Modelleme notebook’unun 9.5 ve 9.6 bölümlerinde DAE çıkarımı 32 bit kayan
noktalı sayılarla yapılır. Aynı 720 test çiftinde iki alternatif CPU hesaplama
yoluyla ölçülen en büyük SNR farkı 0,00000081 dB, Linux karşılaştırmasında
bildirilen fark yaklaşık 0,0000013 dB’dir. DAE çıkış SNR’ı ve SNR iyileşmesi
için mutlak sınır 0,000002 dB’dir. PRD için bağıl tolerans 0,00000025, mutlak
tolerans 0,0000001’dir. Kalan dalga şekli karşılaştırmaları için bağıl ve mutlak
tolerans 0,0000001’dir. Veri ve checkpoint özetleri birebir eşleşmelidir.
9.5’teki NeuroKit TP/FP/FN sayımları da her çift için tam eşitlikle doğrulanır.

Kayıtlı sonuçları koruyarak aynı deneyin iki çalıştırması için ayrı çıktı
dizinleri kullanılabilir.

```powershell
make bench BENCH_OUT=results/deneme/kosu_1/results.csv
make bench BENCH_OUT=results/deneme/kosu_2/results.csv
```

Karşılaştırmada yöntem ve çift kimlikleri ile `time_ms` dışındaki sütunlar
kullanılır. Her çalıştırma varsayılan beş yöntem ve 720 test çifti için 3.600
satır üretir. Streamlit ve test hedefleri aynı Python ortamıyla çalışır.
