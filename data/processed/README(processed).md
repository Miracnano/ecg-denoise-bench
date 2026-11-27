# İşlenmiş ECG veri kümesi

Bu klasördeki sinyaller ve atım konumları PhysioNet'teki MIT-BIH Arrhythmia Database ile MIT-BIH Noise Stress Test Database kayıtlarından türetildi. İki kaynak veri tabanı ve bu türetilmiş veri paketi [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/) kapsamındadır.

- George Moody ve Roger Mark, MIT-BIH Arrhythmia Database, v1.0.0. [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) · [DOI](https://doi.org/10.13026/C2F305)
- George Moody ve Roger Mark, MIT-BIH Noise Stress Test Database, v1.0.0. [PhysioNet](https://physionet.org/content/nstdb/1.0.0/) · [DOI](https://doi.org/10.13026/C2HS3T)
- Moody ve Mark, MIT-BIH Arrhythmia Database'in özgün makalesi. [IEEE](https://doi.org/10.1109/51.932724)
- Moody, Muldrow ve Mark, *A noise stress test for arrhythmia detectors*, 1984. [Özgün yayın](https://ecg.mit.edu/george/publications/nst-cinc-1984.pdf)
- Pollard ve diğerleri, *PhysioNet as a global platform for biomedical research*, 2026. [Nature Health](https://doi.org/10.1038/s44360-026-00096-z)

Veri paketi, 10 saniyelik MLII pencerelerini ve BW, MA, EM gürültüleri eklenerek üretilen eşleşmeleri içerir. Sinyal dizileri, referans dizisi, manifest, atım anotasyonları ve doğrulama metaverisi birlikte kullanılır. Üretim betiği proje kökündeki src/make_dataset.py dosyasıdır.

Bu lisans bildirimi veri paketine aittir.
