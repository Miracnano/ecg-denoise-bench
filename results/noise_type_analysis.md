# Gürültü tipine göre yöntemlerin başarısı ve EM neden zor?

Bu yorum 2026-10-27 tarihli benchmark koşusuna aittir. Aşağıdaki dosya özeti analiz edilen sonuçları tanımlar. Sonuçlar yenilenirse yorum yeniden gözden geçirilmelidir.
Dataset: `86ef862f1132266b431dca8596ea512b0822390caf658fc44b0e9b3ede412b6e`. İncelenen `results.csv` SHA-256: `2ce51f71e6da3ef4d8b6b6baf7e740bcf4a5dda6fdf022a13eb3d6cbf6ade351`.

## Ölçüt ve kapsam

Burada “iyi”, öncelikle **ortalama SNR iyileşmesinin yüksek olması** anlamındadır. R tepesi başarısı ayrı bir değerlendirmedir.
Test kayıtları 119, 121, 123; 60 ayrı temiz 10 saniyelik segment vardır. Her yöntem 720 çifti görür.
Her gürültü tipinde 240 çift ve dört SNR düzeyinin her birinde 60 çift bulunur. Ortalama değerler SNR düzeylerini eşit ağırlıkla içerir.
Bunlar üç test kaydı üzerindeki betimleyici sonuçlardır; bağımsız hasta sayısını veya istatistiksel anlamlılığı göstermez. Her SNR düzeyi için bağımsız gürültü penceresi çekilmiştir; SNR karşılaştırmaları aynı gürültü parçasının yalnızca ölçek değiştirdiği bir deney değildir.

## 1. Hangi yöntem hangi gürültüde iyi?

Ortalama SNR iyileşmesi (dB):

| Yöntem | bw | ma | em |
|---|---:|---:|---:|
| ecg_clean | +5.38 | +2.90 | -0.02 |
| bandpass | +7.22 | +2.98 | +0.53 |
| wavelet | +4.11 | +1.74 | +0.27 |
| nlms | +0.27 | -1.63 | -2.43 |
| dae | +3.79 | +3.72 | +2.99 |


- **BW:** Bandpass +7,22 dB ile ilk sırada, ecg_clean +5,38 dB ile ikinci sırada. Bandpass dört SNR düzeyinin hepsinde diğer yöntemlerden yüksek ortalama verir. Ancak 12 dB'de onun da ortalaması −0,74 dB'dir: diğerlerinden iyi olması her durumda faydalı olması anlamına gelmez.
- **MA:** Autoencoder +3,72 dB ile en yüksek toplu ortalamayı verir. −6 ve 0 dB'de autoencoder, 6 ve 12 dB'de bandpass öndedir. ecg_clean (+2,90 dB) ile bandpass (+2,98 dB) toplu ortalamaları yakındır; metrik ve koşul değişince sıralama değişebilir.
- **EM:** Autoencoder +2,99 dB ile en yüksek toplu ortalamayı verir. Bandpass +0,53 dB, wavelet +0,27 dB ile daha sınırlı iyileşme sağlar. ecg_clean yaklaşık sıfır (−0,02 dB), NLMS −2,43 dB'dir.

Bu toplu sıralamalar üç test kaydının her biri ayrı incelendiğinde de BW'de bandpass, EM'de autoencoder için korunur; MA'da kayıt 119'da ecg_clean öne çıkar. Dolayısıyla genel bir yöntem üstünlüğü çıkarmıyoruz.

## 2. Giriş SNR'ına göre EM sonuçları

Düşük giriş SNR'larında autoencoder belirgin iyileşme sağlıyor. Tablo, EM gürültüsü için her giriş SNR düzeyindeki ortalamaları gösteriyor.

| Giriş SNR | ecg_clean | bandpass | wavelet | nlms | dae |
|---|---:|---:|---:|---:|---:|
| -6 dB | +2.43 | +2.32 | +3.97 | +2.52 | +8.66 |
| +0 dB | +1.87 | +2.07 | +2.84 | +0.28 | +5.62 |
| +6 dB | -0.21 | +0.51 | -0.43 | -3.57 | +1.49 |
| +12 dB | -4.17 | -2.76 | -5.32 | -8.94 | -3.82 |


−6 dB EM'de autoencoder +8,66 dB, bandpass +2,32 dB verir. 12 dB'de ise hepsi negatiftir; bandpass −2,76 dB ile en az kötüleşen yöntemdir.
EM çiftlerinin autoencoder'da %26,25'i, bandpass'ta %33,33'ü, ecg_clean'de %41,25'i, wavelet'te %40'ı, NLMS'de %63,33'ü kötüleşir.
Bir grubun ortalaması, her segmentin aynı yönde değiştiği anlamına gelmez.

## 3. Spektrum ne söylüyor?

Notebook 01'in 3b bölümü gürültü kayıtlarının ilk 60 saniyesini inceler. Burada ek olarak benchmark'ta gerçekten kullanılan test pencereleri değerlendirildi.
Eklenen gürültü bileşeni yaklaşık olarak `noisy[pair_id] - clean[clean_idx]` ile çıkarıldı; `noise_ref` bu hesapta kullanılmadı.
Her 10 saniyelik pencereye Welch uygulandı; PSD toplamı ile normalize edilen bant payları daha sonra pencereler arasında eşit ağırlıkla ortalandı.

| Sinyal | Pencere sayısı | <0,5 Hz | 0,5–40 Hz | >40 Hz |
|---|---:|---:|---:|---:|
| clean | 60 | %9.40 | %90.44 | %0.16 |
| bw | 240 | %95.70 | %4.10 | %0.20 |
| ma | 240 | %65.67 | %31.56 | %2.77 |
| em | 240 | %41.65 | %58.21 | %0.14 |


Parametreler: fs=360 Hz, Hann pencere, nperseg=2048, noverlap=1024, detrend=False, scaling=density; frekans adımı 0,17578125 Hz.
Bant payları bu ayrık Welch tahminine aittir. Filtrenin gerçekte çıkaracağı enerji yüzdesi değildir; Butterworth geçişi ideal dikdörtgen bant değildir.
Normalize spektrum grafiğinde her pencerenin tahmini PSD alanı 1 yapılmıştır; çizgiler mutlak mV gücünü veya SNR şiddetini göstermez.

- BW gücünün yaklaşık %95,70'i 0,5 Hz altındadır. Bandpass'ın yüksek geçiren kısmıyla ayrılabilecek büyük bir düşük frekans bileşeni bulunması, BW'deki yüksek iyileşmeyle uyumludur.
- MA'da 0,5–40 Hz payı yaklaşık %31,56'dır. Düşük frekanslı bölümün bir kısmı azaltılabilir; ECG bandındaki bölüm ise yalnızca kesim frekanslarıyla kolayca ayrılamaz. NSTDB kayıtları baskın gürültü tipine göre adlandırılmıştır; MA'nın her penceresi yalnızca yüksek frekanslı EMG içermez.
- EM'de bu pay yaklaşık %58,21; temiz hedefte %90,44'tür. EM'nin önemli bir bölümü ECG'nin korunmak istendiği bantta kalır. Kesimi daha agresif yapmak, hedef ECG bileşenlerini de değiştirebilir.

İlk 60 saniyelik eski PSD yüzdeleriyle bu değerlerin aynı olması beklenmez: pencereler, süre, DC işlemi ve örnekleme kapsamı farklıdır.
PSD çakışması açıklamayı destekler; zaman içindeki şekli veya hangi bileşenin her hataya neden olduğunu tek başına belirlemez.

## 4. EM neden zor? Kanıt ve yorum

**Genel kaynak bilgisi:** PhysioNet, elektrot hareketi artefaktının atım benzeri biçimler oluşturabildiğini ve basit filtrelerle kolay giderilemediğini açıklar. Bu, yalnızca frekans değil dalga şekli ayrımının da zorlaşması demektir. [NSTDB açıklaması](https://www.physionet.org/content/nstdb/1.0.0/)

**Bu benchmark ile uyumlu açıklamalar:**

1. **Bandpass ve ecg_clean:** ECG ile aynı frekanslardaki bozulma filtreden geçebilir. Daha fazla bastırma, gerçek ECG'yi de bozabilir. Mevcut kodda bandpass 0,5–40 Hz ileri/geri Butterworth uygular; ecg_clean ayrı bir NeuroKit2 yöntemidir. Bunların EM ortalamalarının düşük kalması bu ayrım zorluğuyla uyumludur.
2. **Wavelet:** Kod bütün detay katsayılarına aynı evrensel soft eşiği uygular ve kaba yaklaşımı sıfırlar. Büyük artefakt katsayıları eşikten kurtulabilir; küçük gerçek ECG katsayıları küçülebilir. Soft threshold'un büyük katsayıları da küçülttüğü kütüphane davranışıdır. Bu mekanizma olası açıklamadır; hatayı bileşenlerine ayıran bir deney yapmadık. [PyWavelets eşikleme](https://pywavelets.readthedocs.io/en/latest/ref/thresholding-functions.html)
3. **NLMS:** İkinci NSTDB kanalı eklenen kanalın kopyası değildir. Başarı, bu referanstan gürültünün ne kadar tahmin edilebildiğine bağlıdır. Ayrıca kod her 10 saniyede katsayıları sıfırdan başlatır. Bu ayarlarla EM ortalamasının negatif olması ölçülmüş sonuçtur; zayıf referans ilişkisi, adaptasyon ve ECG'den yanlış bileşen çıkarma olası nedenlerdir. Hangisinin baskın olduğunu veya sayısal kararsızlık bulunduğunu kanıtlamadık.
4. **Autoencoder:** Sabit frekans kesimi yerine eğitimdeki örüntüleri kullanır. Düşük SNR'lı EM'deki yüksek iyileşme bunun yararlı olabileceğiyle uyumludur. Fakat bu sonuç mimarinin iç mekanizmasını veya genel klinik üstünlüğünü kanıtlamaz. 12 dB'deki negatif sonuç da modelin hedef biçimini kusursuz korumadığını gösterir.

Gürültü türleri tek bir bileşenin saf kayıtları değildir: WFDB açıklaması EM'de taban kayması ve kas bileşenlerinin de bulunduğunu belirtir. [WFDB NST kılavuzu](https://physionet.org/physiotools/wag/nst-1.htm)

## 5. Negatif iyileşme nasıl yorumlanmalı?

Bir segment için `SNR_imp < 0`, temizleme sonrası hedefe göre karesel hatanın giriştekinden büyük olmasıdır. Hata; kalan gürültüye ek olarak yöntemden kaynaklanan hedef bozulmasını da içerir.
12 dB gibi nispeten az gürültülü girdilerde yöntemin yaptığı değişiklik, çıkardığı gürültüden daha fazla hata getirebilir. Bu durum burada yalnızca EM'ye özgü değildir: 12 dB'deki 15 yöntem/gürültü ortalamasının hepsi negatiftir.
Negatif sonuçlar sıfıra kırpılmadı ve ortalamadan çıkarılmadı.

## Sonuç

Bu testte BW için bandpass, MA ve EM'nin bütün SNR'lar üzerinden ortalamasında autoencoder öndedir. EM'nin zorluğu, korunacak ECG bandına taşan ve atım benzeri olabilen bozulmayla tutarlıdır. Buna rağmen EM'de bütün yöntemler her koşulda başarısız değildir; düşük SNR'lı EM'de autoencoder belirgin kazanım sağlar. Sonuç, SNR düzeyi ve kötüleşen segment oranıyla birlikte okunmalıdır.

Bu çalışma mevcut parametreleri yorumlar; veri üretimi, model eğitimi, yöntem ayarı veya benchmark yeniden çalıştırılmadı. Train/test overfitting değerlendirmesi bu sorunun kapsamında tamamlanmış sayılmaz.
