# RecommenderSystem

Bu repo, recommender system dersi için yapılan **müzik öneri sistemi** projesini içermektedir.

## Proje özeti

Üç müzik veri seti üzerinde ilk veri analizi, k-core filtreleme ve kullanıcı bazlı zamansal train/validation/test split çalışması yapılmıştır:

| Veri seti | Kaynak |
|---|---|
| Music4All-Onion | <https://doi.org/10.5281/zenodo.15394646> |
| LFM-BeyMS | <https://doi.org/10.5281/zenodo.3784764> |
| Yambda (50m, listens) | <https://huggingface.co/datasets/yandex/yambda> |

**Sonuçların tamamı için [`DATA_SUMMARY.md`](DATA_SUMMARY.md) dosyasına bakın.** Bu dosya; veri setlerinin genel bilgilerini, k-core sonuçlarını, split sonuçlarını, density/sparsity değerlerini, content feature kapsamını, bilinen sınırlamaları ve yeniden üretme adımlarını içerir. Sonuçları okumak için kod çalıştırmaya gerek yoktur.

## Klasör yapısı

| Dosya | Açıklama |
|---|---|
| `DATA_SUMMARY.md` | Tüm analiz sonuçlarının özeti |
| `analysis_common.py` | Ortak yardımcı fonksiyonlar (istatistik, k-core) |
| `analyze_yambda.py`, `analyze_lfm.py`, `analyze_m4a_count.py`, `analyze_m4a_ts.py` | Veri setlerinin temel analizi |
| `m4a_ts_dates.py` | Music4All zaman damgası kontrolü (1970 kaydı, gerçek tarih aralığı) |
| `coverage_m4a.py` | Music4All content feature kapsama oranları |
| `prep_m4a.py` | Music4All timestamp dosyasını split için hazırlar |
| `make_splits_v2.py` | **Geçerli split**; parquet dosyalarını `splits_v2/` altına yazar |
| `density_and_longtail_v2.py` | Density/sparsity ve long-tail grafikleri |
| `figures/` | Long-tail grafikleri (train, k=5) |
| `results_*.json` | Scriptlerin ürettiği sonuç dosyaları (`results_v2_*` geçerli split'e aittir) |
| `split_eval.py`, `make_splits.py`, `results_split_*.json`, `results_final_split_*.json` | Eski split yöntemi, **kullanılmaz** (aşağıya bakın) |

## Metodoloji (kısaca)

1. Her kullanıcının zamana göre son ~%20'si **test**.
2. Kalanın son ~%10'u **validation**.
3. **k=5** filtresi (yinelemeli, satır/olay bazlı) yalnızca **train** üzerinde.
4. Validation ve test'ten, filtrelenmiş train'de bulunmayan kullanıcı/öğelerin satırları çıkarılır.

Final değerlendirme için k=5 yalnızca (train + validation) üzerine uygulanır (`trainval`) ve test buna göre temizlenir (`test_final`). **Deduplication yapılmaz.**

Önceki yöntemde k-core split'ten önce tüm veriye uygulanıyordu; bu, test bilgisini ön işlemeye sızdırdığı için değiştirildi. Ayrıntılar ve sınırlamalar `DATA_SUMMARY.md` içindedir.

## Ham veri ve split dosyaları repo'da yoktur

Ham veri (~17,5 GB) ve üretilen split dosyaları (`splits_v2/`, ~2,8 GB) boyutları nedeniyle repo'ya **eklenmemiştir** (`.gitignore`). Ham veriyi indirme adresleri ve scriptleri çalıştırma sırası `DATA_SUMMARY.md` içindeki "Nasıl yeniden üretilir" bölümündedir.

## Gereksinimler

Python 3.10, `numpy 2.2.6`, `pandas 2.3.2`, `pyarrow 21.0.0`, `matplotlib 3.10.5` (yalnız grafikler için). Scriptler repo'nun kök dizininden çalıştırılır; ham veri `data/` klasörü altında beklenir.

## NOT: Paylaşılan split dosyaları

Paylaşılması gereken dosyalar `splits_v2/` içindekilerdir. **Daha önce paylaşılmış eski `train_*` / `test_*` dosyaları (tek train/test ayrımı) kullanılmamalıdır.** İki sürümde bazı dosya adları aynıdır; eskilerinde `val_*`, `trainval_*` ve `test_final_*` dosyaları yoktur.

| Dosya | Ne için |
|---|---|
| `train_*` | Hiperparametre ayarında eğitim |
| `val_*` | Hiperparametre seçimi |
| `trainval_*` | Final modelin eğitimi |
| `test_final_*` | **Final değerlendirme** |
| `test_*` | `train_*`'e göre temizlenmiş test |

Her dosyada `user_id`, `item_id`, `timestamp` sütunları vardır; kimlikler özgün haldedir. Modele vermeden önce kimliklerin indekslere çevrilmesi gerekebilir. Music4All'da `item_id` metindir, Yambda'da `timestamp` göreli 5 saniyelik birimdir.

Neden sadece split dosyaları paylaşılıyor, diğerlerinde ne var:

Ham indirilen dosyalarda (`music4all_onion/`, `lfm_beyms/`, `yambda/`, ~17,5 GB) şunlar vardır:

- Ham, işlenmemiş etkileşim dosyaları (filtrelenmemiş, bölünmemiş)
- Content feature dosyaları (genres, tags, musicnn, mfcc_stats, gems, chroma_bow, vad_bow, essentia, lyrics dosyaları vb.)
- LFM-BeyMS'in açılmış zip içeriği (13,2 GB'lık `events.tsv` dahil)

Bunlar paylaşılmıyor çünkü:

- Boyut çok büyük, Drive/OneDrive'ın boş alanına sığmıyor.
- Şu an model eğitmek için bu ham dosyalara ihtiyaç yok; split dosyaları yeterli.
- Content feature dosyaları RQ3 (content-enhanced CF) deneyine geçildiğinde gerekecek; o aşamada ayrıca paylaşılır.
- Ham veriye ihtiyaç olursa herkes `DATA_SUMMARY.md`'deki adreslerden indirip scriptlerle split'leri yeniden üretebilir.
