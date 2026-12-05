# RecommenderSystem

Bu repo, recommender system dersi için yapılan **müzik öneri sistemi** projesini içermektedir.

## Proje özeti

Üç müzik veri seti üzerinde ilk veri analizi, k-core filtreleme ve kullanıcı bazlı zamansal train/test split çalışması yapılmıştır:

| Veri seti | Kaynak |
|---|---|
| Music4All-Onion | <https://doi.org/10.5281/zenodo.15394646> |
| LFM-BeyMS | <https://doi.org/10.5281/zenodo.3784764> |
| Yambda (50m, listens) | <https://huggingface.co/datasets/yandex/yambda> |

**Sonuçların tamamı için [`DATA_SUMMARY.md`](DATA_SUMMARY.md) dosyasına bakın.** Bu dosya; veri setlerinin genel bilgilerini, k-core sonuçlarını, train/test split sonuçlarını, content feature kapsamını, bilinen sınırlamaları ve yeniden üretme adımlarını içerir. Sonuçları okumak için kod çalıştırmaya gerek yoktur.

## Klasör yapısı

| Dosya | Açıklama |
|---|---|
| `DATA_SUMMARY.md` | Tüm analiz sonuçlarının özeti |
| `analysis_common.py` | Ortak yardımcı fonksiyonlar (istatistik, k-core) |
| `analyze_yambda.py`, `analyze_lfm.py`, `analyze_m4a_count.py`, `analyze_m4a_ts.py` | Veri setlerinin temel analizi |
| `m4a_ts_dates.py` | Music4All zaman damgası kontrolü (1970 kaydı, gerçek tarih aralığı) |
| `coverage_m4a.py` | Music4All content feature kapsama oranları |
| `prep_m4a.py` | Music4All timestamp dosyasını split için hazırlar |
| `split_eval.py` | k=5 + zamansal split sayımı (cold-item çıkarmadan) |
| `make_splits.py` | Nihai split (k=5 + zamansal + cold-item çıkarma); parquet dosyalarını yazar |
| `results_*.json` | Scriptlerin ürettiği sonuç dosyaları |

## Metodoloji (kısaca)

- **k-core:** k=5, yinelemeli, satır/olay bazlı.
- **Split:** Kullanıcı bazlı zamansal split; her kullanıcının son `n // 5` satırı test.
- **Cold-item exclusion:** Test'te olup train'de hiç geçmeyen öğelerin satırları test'ten çıkarılır.
- **Deduplication yapılmaz:** Olay bazlı (event-level) veri olduğu gibi korunur.

Ayrıntılar ve gerekçeler `DATA_SUMMARY.md` içindedir.

## Ham veri ve split dosyaları repo'da yoktur

Ham veri (~17,5 GB) ve üretilen split dosyaları (~1,4 GB) boyutları nedeniyle repo'ya **eklenmemiştir** (`.gitignore`). Ham veriyi indirme adresleri ve scriptleri çalıştırma sırası `DATA_SUMMARY.md` içindeki "Nasıl yeniden üretilir" bölümündedir.

## Gereksinimler

Python 3.10, `numpy 2.2.6`, `pandas 2.3.2`, `pyarrow 21.0.0`. Scriptler repo'nun kök dizininden çalıştırılır; ham veri `data/` klasörü altında beklenir.
