# Veri Seti Analizi ve Split Özeti

Müzik öneri sistemi (recommender system) projesi için üç veri setinin ilk analizi, filtreleme ve train/validation/test split sonuçları.
Bu dosyadaki **tüm sayılar** `results_*.json` dosyalarından ve ilgili scriptlerin çıktısından alınmıştır; elle tahmin edilen değer yoktur.
Aksi belirtilmedikçe "satır" = bir etkileşim/dinleme olayı (event-level, tekilleştirme yok).

İçindekiler: [1. Veri setleri](#1-veri-setleri--genel-bilgi) · [2. k-core](#2-k-core-filtreleme-sonuçları) · [3. Preprocessing ve split](#3-preprocessing-ve-split) · [4. Content feature kapsamı](#4-content-feature-kapsamı) · [5. Dikkat edilecek noktalar](#5-dikkat-edilmesi-gereken-noktalar--bilinen-sınırlamalar) · [6. Yeniden üretme](#6-nasıl-yeniden-üretilir) · [7. Dosya–sonuç eşleşmesi](#7-kullanılan-kaynaklardosyalar)

---

## 1. Veri setleri — genel bilgi

| | Yambda (50m, listens) | Music4All-Onion | LFM-BeyMS |
|---|---|---|---|
| Kaynak | Hugging Face: <https://huggingface.co/datasets/yandex/yambda> — dosya: `flat/50m/listens.parquet` | Zenodo: <https://doi.org/10.5281/zenodo.15394646> | Zenodo: <https://doi.org/10.5281/zenodo.3784764> (kavram DOI; dosya sürüm kaydı `3784765` altında) |
| Lisans (kaynağın metadata alanına göre) | Apache-2.0 | CC BY 4.0 | CC BY 4.0 |
| Kullanılan etkileşim dosyası | `listens.parquet` | `userid_trackid_timestamp.tsv.bz2` (olay bazlı, zaman damgalı) ve `userid_trackid_count.tsv.bz2` (play count) | `dataset/events.csv` |
| Kullanıcı | 9.238 | 119.140 | 4.148 |
| Öğe (track) | 877.168 | 56.512 | 1.084.922 |
| Etkileşim satırı | 46.467.212 | 252.984.396 (timestamp dosyası, olay) <br> 50.016.042 (count dosyası, tekil kullanıcı–track çifti) | 16.687.363 (olay) |
| Tekil (kullanıcı, öğe) çifti | 13.268.889 | 50.016.042 | 5.329.434 |
| Zaman aralığı | Ham değer 0 – 26.000.000 (5 saniyelik birim, **göreli**; mutlak tarih yok) ≈ 1.504,6 gün | 2005-02-14 01:07:46 – 2020-03-20 12:59:51 (1970 epoch-sıfır kaydı hariç, bkz. §5) | 2005-02-14 00:31:16 – 2014-09-01 23:56:08 (UTC) |

**Yambda sürümü** — Version: `4dcfdd370180347ac75f6ece07d76cac196e3da4`, downloaded on 2026-12-04.
SHA256 (`listens.parquet`, 369.110.332 bayt): `eed9cbd094af1e189507d2f8132a0dc9653b90e65480125c7cdccd601e0592d1` (Hugging Face'in bu dosya için yayımladığı LFS hash'i ile aynı).
Revision, indirme anında kaydedilmemiştir; 2026-12-08'de okunan `main` commit'idir. Deponun son değişiklik tarihi (2026-11-11) indirme tarihinden öncedir.

### Density ve sparsity (k=5 sonrası, `splits_v2`)

density = tekil (kullanıcı, öğe) çifti / (kullanıcı × öğe); sparsity = 1 − density. Tekrar dinlemeler bir kez sayılır. Kullanıcı ve öğe sayıları ilgili dosyanın kendisindekilerdir. Kaynak: `results_v2_density.json`.

| Veri seti | Dosya | Kullanıcı | Öğe | Tekil çift | Density | Sparsity |
|---|---|---|---|---|---|---|
| Music4All-Onion | trainval | 116.322 | 56.387 | 41.706.397 | %0,64 | %99,36 |
| | test_final | 116.322 | 56.375 | 16.954.113 | %0,26 | %99,74 |
| LFM-BeyMS | trainval | 4.148 | 393.374 | 3.698.454 | %0,23 | %99,77 |
| | test_final | 4.147 | 298.004 | 1.275.423 | %0,10 | %99,90 |
| Yambda | trainval | 9.232 | 311.822 | 10.510.120 | %0,37 | %99,63 |
| | test_final | 9.211 | 252.088 | 4.138.634 | %0,18 | %99,82 |

### Kullanıcı başına ve öğe başına etkileşim dağılımı (satır bazlı)

| | Kullanıcı başına (min / medyan / ortalama / maks.) | Öğe başına (min / medyan / ortalama / maks.) |
|---|---|---|
| Yambda | 6 / 3.023,5 / 5.030,0 / 27.617 | 1 / 3 / 52,97 / 41.984 |
| Music4All (count, çift sayısı) | 1 / 175 / 419,8 / 12.269 | 1 / 434 / 885,1 / 24.913 |
| Music4All (timestamp, olay) | 1 / 468 / 2.123,4 / 243.384 | 52 / 1.896 / 4.476,6 / 233.427 |
| LFM-BeyMS | 9 / 3.766 / 4.023,0 / 11.177 | 1 / 3 / 15,38 / 5.477 |

Music4All count değerleri (kullanıcı–track çifti başına çalma sayısı): min 1, medyan 2, ortalama 5,06, maks. 60.863; toplam çalma sayısı 252.984.396 (timestamp dosyasındaki olay sayısıyla aynı).

Music4All timestamp dosyasında yıllara göre olay sayısı (`results_m4a_dates.json`): 2005: 248.603 · 2006: 951.574 · 2007: 2.327.214 · 2008: 4.135.665 · 2009: 7.452.974 · 2010: 12.039.800 · 2011: 20.178.391 · 2012: 39.277.930 · 2013: 35.069.320 · 2014: 33.710.223 · 2015: 24.360.525 · 2016: 18.483.418 · 2017: 17.285.147 · 2018: 17.285.524 · 2019: 16.798.748 · 2020: 3.379.339 · 1970: 1.

---

## 2. k-core filtreleme sonuçları

> Bu bölümdeki tablolar **ham verinin tamamı** üzerinde yapılan keşif analizidir (k eşiğini karşılaştırmak için). Model verisini üreten k-core yalnızca train üzerinde uygulanır; geçerli sayılar §3'tedir.

**Tanım (kodda uygulanan):** Yinelemeli k-core. Kullanıcı **ve** öğe için satır sayısı ≥ k olana kadar, eşiğin altında kalanlar silinerek tekrarlanır. Sayım **satır/olay bazlıdır** (tekil çift bazlı değil). Kod: `analysis_common.kcore`, `split_eval.kcore_mask`.

| Veri seti | k | Kullanıcı | Öğe | Satır |
|---|---|---|---|---|
| **Yambda** | ham | 9.238 | 877.168 | 46.467.212 |
| | 3 | 9.237 | 455.506 | 45.936.741 |
| | **5** | **9.236** | **353.265** | **45.588.881** |
| | 10 | 9.212 | 250.425 | 44.909.251 |
| **Music4All** (count, çift) | ham | 119.140 | 56.512 | 50.016.042 |
| | 3 | 117.383 | 56.487 | 50.013.398 |
| | 5 | 115.780 | 56.450 | 50.007.655 |
| | 10 | 112.062 | 56.305 | 49.980.663 |
| **Music4All** (timestamp, olay) | ham | 119.140 | 56.512 | 252.984.396 |
| | 3 | 117.895 | 56.512 | 252.982.564 |
| | **5** | **116.831** | **56.512** | **252.978.828** |
| | 10 | 114.400 | 56.512 | 252.961.952 |
| **LFM-BeyMS** | ham | 4.148 | 1.084.922 | 16.687.363 |
| | 3 | 4.148 | 603.844 | 16.061.107 |
| | **5** | **4.148** | **452.694** | **15.544.915** |
| | 10 | 4.147 | 290.745 | 14.471.941 |

Music4All için iki ayrı satır vardır çünkü iki dosyada "satır"ın anlamı farklıdır (count dosyası = tekil çift, timestamp dosyası = tekil olay). **Split'te kullanılan Music4All verisi timestamp dosyasıdır** (zamansal sıralama için zaman damgası gerekir).

### k=5 seçimi

k=5 eşiği **proje ekibinin kararıdır**. Alınan karar için veri tarafında görülen sonuç (k=5 uygulandığında ham veriye göre):

| | Kaybedilen kullanıcı | Kaybedilen öğe | Kaybedilen satır |
|---|---|---|---|
| Yambda | 2 (%0,02) | 523.903 (%59,73) | 878.331 (%1,89) |
| Music4All (timestamp) | 2.309 (%1,94) | 0 (%0) | 5.568 (%0,0022) |
| LFM-BeyMS | 0 (%0) | 632.228 (%58,28) | 1.142.448 (%6,85) |

**Ekip gerekçesi:** Kullanıcı sayısı eşik yükseldikçe neredeyse hiç değişmez (örn. Music4All count: 119.140 → 115.780 [k=5]; LFM-BeyMS: 4.148 → 4.148 sabit), ama öğe (track) sayısı Yambda ve LFM-BeyMS'te ciddi düşer:

| | Ham | k=3 | k=5 | k=10 |
|---|---|---|---|---|
| Yambda (öğe) | 877.168 | 455.506 | 353.265 | 250.425 |
| LFM-BeyMS (öğe) | 1.084.922 | 603.844 | 452.694 | 290.745 |

- **k=3 çok yumuşaktır:** Long-tail'in (çok az dinlenen track'lerin) büyük kısmı veride kalır. Bu da seyreklik (sparsity) sorununu yeterince çözmez ve modelin anlamlı sinyal öğrenmesini zorlaştırır.
- **k=10 çok agresiftir:** Öğelerin yaklaşık %71–73'ü silinir (Yambda'da 877.168 → 250.425, LFM-BeyMS'te 1.084.922 → 290.745). Bu kadar büyük veri kaybı risklidir.
- **k=5 ikisinin ortasıdır:** Literatürde de sık kullanılan bir eşik olarak, veriyi anlamlı şekilde yoğunlaştırıp seyrekliği azaltırken aşırı veri kaybına yol açmaz.

Yani k=5 kararı keyfi değildir; eldeki gerçek sayılara (özellikle öğe sayısındaki düşüş oranına) bakılarak verilmiş bir dengeleme kararıdır. (Literatürdeki yaygınlık iddiası ekibin gerekçesidir; bu repo'daki kodla doğrulanmamıştır.)

Yukarıdaki tabloyla tutarlı veri-temelli gözlem (k=5'in ham veriye göre etkisi): Yambda ve LFM-BeyMS'te öğelerin yaklaşık %58–60'ı elenir, ancak satırların %2–7'si kaybolur; Music4All'da neredeyse hiçbir şey elenmez.

---

## 3. Preprocessing ve split

Note: an earlier split pipeline (k-core applied before the split) was found to leak test information into preprocessing and has been replaced by the procedure below; its output files have been removed.

### Sıra (kod: `make_splits_v2.py`)

Her kullanıcının satırları zamana göre sıralanır; eşit zaman damgasında dosyadaki özgün sıra korunur.

1. **Test:** her kullanıcının son ~%20'si (`n // 5`; n = kullanıcının ham satır sayısı).
2. **Validation:** kalanın son ~%10'u (`(n − n_test) // 10`).
3. **k=5 filtresi yalnızca train üzerinde** (yinelemeli, satır/olay bazlı; kullanıcı ve öğe).
4. **Temizlik:** validation ve test'ten, filtrelenmiş train'de bulunmayan kullanıcı/öğeye ait satırlar çıkarılır. Train'de 5'ten az görülen kullanıcı/öğe 3. adımda elendiği için bunların satırları da çıkar.

**Final değerlendirme için:** `trainval` = k=5 yalnızca (train + validation) üzerine uygulanır; `test_final` = test'in `trainval`'a göre aynı kuralla temizlenmiş halidir. Ayar: `train` ile eğit, `val` ile seç. Final: `trainval` ile eğit, `test_final` ile ölç.

**Deduplication yapılmaz:** tekrar dinlemeler olduğu gibi korunur (RQ4, repeat-vs-discovery için gerekli).

### Satır, kullanıcı ve öğe sayıları

"Düşen satır": train ve trainval için k=5 filtresinde; val, test ve test_final için temizlikte çıkarılan. Yüzde, o parçanın filtrelemeden önceki satır sayısına göredir. Kaynak: `results_v2_<veri seti>.json`.

#### Music4All-Onion (ham: 252.984.396 satır)

| Parça | Satır | Kullanıcı | Öğe | Düşen satır (%) |
|---|---|---|---|---|
| train | 182.235.112 | 116.322 | 55.870 | 8.836 (%0,005) |
| validation | 20.181.258 | 113.530 | 55.815 | 10.010 (%0,05) |
| test | 50.473.961 | 116.322 | 55.858 | 75.219 (%0,15) |
| trainval | 202.427.348 | 116.322 | 56.387 | 7.868 (%0,004) |
| test_final | 50.537.415 | 116.322 | 56.375 | 11.765 (%0,02) |

#### LFM-BeyMS (ham: 16.687.363 satır)

| Parça | Satır | Kullanıcı | Öğe | Düşen satır (%) |
|---|---|---|---|---|
| train | 11.027.732 | 4.148 | 368.576 | 990.485 (%8,2) |
| validation | 1.129.711 | 4.144 | 220.534 | 203.620 (%15,3) |
| test | 2.706.398 | 4.146 | 281.227 | 629.417 (%18,9) |
| trainval | 12.316.779 | 4.148 | 393.374 | 1.034.769 (%7,8) |
| test_final | 2.786.237 | 4.147 | 298.004 | 549.578 (%16,5) |

#### Yambda (ham: 46.467.212 satır)

| Parça | Satır | Kullanıcı | Öğe | Düşen satır (%) |
|---|---|---|---|---|
| train | 32.707.993 | 9.230 | 294.637 | 755.794 (%2,3) |
| validation | 3.567.614 | 9.182 | 206.258 | 146.032 (%3,9) |
| test | 8.754.016 | 9.211 | 239.681 | 535.763 (%5,8) |
| trainval | 36.385.671 | 9.232 | 311.822 | 791.762 (%2,1) |
| test_final | 8.847.758 | 9.211 | 252.088 | 442.021 (%4,8) |

### Limitations

- **LFM-BeyMS'te temizlik büyük bir pay çıkarır:** validation satırlarının **%15,3'ü**, test satırlarının **%18,9'u** (test_final için %16,5) düşer. Bu veri setindeki sonuçlar yalnızca train'de en az 5 kez görülen öğeler üzerindeki başarımı ölçer.
- **Split kullanıcı bazlıdır, global zaman kesimi değildir:** bir kullanıcının train satırları, başka bir kullanıcının test döneminden sonraki olayları içerebilir.
- **k=5 eşiği** ham verinin tamamına bakılarak seçilmiştir (§2).

### Split dosyaları

Konum: `splits_v2/` (proje kökünden göreli), toplam 2,80 GB. Repo'da yoktur.

| Veri seti | train | val | test | trainval | test_final |
|---|---|---|---|---|---|
| Music4All-Onion (`*_music4all_onion.parquet`) | 833,8 MB | 101,0 MB | 242,0 MB | 931,2 MB | 242,3 MB |
| LFM-BeyMS (`*_lfm_beyms.parquet`) | 52,1 MB | 5,8 MB | 13,5 MB | 57,8 MB | 13,8 MB |
| Yambda (`*_yambda.parquet`) | 132,3 MB | 16,0 MB | 37,9 MB | 146,6 MB | 38,3 MB |

**Dosya yapısı:** sütunlar `user_id`, `item_id`, `timestamp`; özgün kimlikler; her kullanıcının satırları zaman sırasındadır; zstd sıkıştırma.
- `item_id`: Yambda ve LFM-BeyMS'te sayı; Music4All'da metin (`track_id`), sözlük kodlu.
- `timestamp`: Yambda'da ham 5 saniyelik birim (göreli); LFM-BeyMS'te Unix saniyesi; Music4All'da tarih metninin saat dilimi dönüşümü yapılmadan epoch saniyeye çevrilmiş hali.

---

## 4. Content feature kapsamı

### Music4All-Onion

Etkileşim dosyalarındaki **56.512** track'e göre (count ve timestamp dosyaları aynı track kümesine sahiptir). README'ye göre Onion'da toplam 109.269 track vardır; etkileşim dosyaları bunun bir alt kümesini kullanır.

İndirilen feature dosyaları: `id_genres_tf-idf`, `id_tags_tf-idf`, `id_musicnn`, `id_mfcc_stats`, `id_gems`, `id_chroma_bow`, `id_vad_bow`, `id_essentia`, `id_lyrics_sentiment_functionals`, `id_lyrics_tf-idf` (hepsi `.tsv.bz2`) ve `processed_lyrics.tar.gz`. Diğer ailelerin (jukebox, vgg19, incp, resnet, bert, maest, word2vec, ivec, BLF, COMPARE, emobase, tags_dict, mfcc_bow) **indirilmedi**.

| Dosya | Dosyadaki satır | Kapsanan track (56.512 içinden) | Kapsama |
|---|---|---|---|
| `id_genres_tf-idf` | 109.269 | 56.512 | %100 |
| `id_mfcc_stats` | 109.269 | 56.512 | %100 |
| `id_chroma_bow` | 109.269 | 56.512 | %100 |
| `id_vad_bow` | 109.269 | 56.512 | %100 |
| `id_lyrics_tf-idf` | 109.269 | 56.512 | %100 |
| `id_lyrics_sentiment_functionals` | 109.269 | 56.512 | %100 |
| `processed_lyrics.tar.gz` (109.269 `.txt` dosyası) | 109.269 | 56.512 | %100 |
| `id_gems` | 109.267 | 56.511 | %99,998 |
| `id_musicnn` | 109.268 | 56.511 | %99,998 |
| `id_essentia` | 109.180 | 56.463 | %99,913 |
| `id_tags_tf-idf` | 88.092 | 45.589 | %80,67 |

### LFM-BeyMS

Dataset'teki **1.084.922** track'e göre. Audio feature dosyası **vardır**, ancak `dataset/` değil `creation/` klasöründedir.

| Dosya | Dosyadaki satır | Kapsanan track | Kapsama |
|---|---|---|---|
| `creation/acoustic_features_lfm_id.tsv` (11 Spotify audio feature: danceability, energy, key, loudness, mode, speechiness, acousticness, instrumentalness, liveness, valence, tempo) | 3.471.884 | 1.084.922 | **%100** |
| `dataset/genre_annotations.csv` (tür etiketi) | 167.366 | 167.366 | **%15,43** |
| `creation/genre_annotations.csv` | 320.504 | 167.366 | %15,43 |

Acoustic feature dosyasında 3.595 satırda bir veya daha fazla değer boştur (hepsi boş olan satır yok). Bu 3.595 satırın kaçının dataset track'lerine ait olduğu kontrol edilmemiştir.

**LFM-BeyMS klasör yapısı** (`data/lfm_beyms/extracted/LFM-BeyMS/`): `README.md` · `dataset/` (events.csv, genre_annotations.csv, beyms.csv [2.074 kullanıcı], ms.csv [2.074 kullanıcı], user_groups.csv, mainstreaminess.csv) · `creation/` (events.tsv [13,2 GB, 351.469.333 satır; LFM-1b'nin bir alt kümesi, yaklaşık 1,1 milyar olayın tamamı değil], acoustic_features_lfm_id.tsv, genre_annotations.csv, hofstede.tsv, LFM-1b_users.txt, LFM-1b_users_additional.txt, user_mainstreaminess.txt, world_happiness_report_2018.tsv).

---

## 5. Dikkat edilmesi gereken noktalar / bilinen sınırlamalar

**Zaman**
- **1970 epoch-sıfır kaydı:** Music4All timestamp dosyasında `1970-01-01 01:00:36` tarihli **1 satır** vardır (252.984.396 satırın 1'i). Elle silinmedi; ilgili kullanıcının en eski satırı olduğu için train tarafında yer alır. Gerçek en eski tarih 2005-02-14 01:07:46'dır.
- **Yambda zaman birimi göreli:** Zaman damgası 5 saniyelik birimdir ve mutlak takvim tarihi içermez. Ham aralık 0 – 26.000.000'dır (maksimum tam 26.000.000). Takvim tarihi olarak raporlanamaz.
- **Saat dilimi dönüşümü yapılmadı:** Music4All tarih metinleri olduğu gibi (saat dilimi belirtilmeden) epoch saniyeye çevrildi; LFM-BeyMS Unix saniyesi olarak kullanıldı. Kullanıcı içi sıralama için fark etmez, ancak mutlak saat yorumlanırken dikkat edilmelidir.
- **Zaman eşitliği:** Yambda'nın 5 saniyelik biriminde aynı kullanıcının aynı zaman damgasına sahip çok sayıda satırı olabilir. Eşitlik özgün dosya sırasıyla çözüldü; eşit damgalı satır sayısı ayrıca **sayılmadı**.

**Veri kapsamı**
- **Yambda:** Yalnızca `flat/50m/listens.parquet` indirildi (`multi_event.parquet`, likes/dislikes, 500m, 5b ve embeddings indirilmedi). 9.238 kullanıcı, `listens` dosyasında kaydı olan kullanıcılardır.
- **Music4All:** README 109.269 track diyor; etkileşim dosyalarında yalnızca 56.512 track var. `id_tags_tf-idf` kapsamı %80,67'dir.
- **LFM-BeyMS:** Tür etiketi kapsamı düşüktür (%15,43). Audio feature kapsamı tamdır (%100) ama 3.595 satırda eksik değer vardır.
- **Lisans:** Yukarıdaki lisanslar Zenodo / Hugging Face metadata alanlarındandır. LFM-BeyMS, LFM-1b'den türetilmiştir; LFM-1b'nin kendi kullanım koşulları **kontrol edilmedi**.

**Metodoloji**
- **Satır bazlı k-core:** eşikler tekil çift değil satır/olay sayısı üzerindendir.
- **Deduplication yok:** aynı kullanıcı–track çifti hem train'de hem test'te bulunabilir (bilinçli karar).
- **Parça oranları yaklaşıktır:** `n // 5` ve `// 10` yuvarlaması ile temizlik nedeniyle tam %72 / %8 / %20 değildir.
- Split ile ilgili sınırlamalar: §3 "Limitations".
- **Music4All satırları dosyada kullanıcıya göre bitişik değildir;** `make_splits_v2.py` kullanıcıları ID aralıklarına bölerek işler.

**Teknik**
- Music4All timestamp dosyası (253M satır) bellek açısından zordur. `analyze_m4a_ts.py` ve `m4a_ts_dates.py` chunk'lı çalışır. Geliştirme sırasında boş RAM 3,6–5 GB civarındaydı ve `chunksize` yüksek verildiğinde bellek hatası alındı; yetersiz RAM'de `chunksize` değerlerini küçültün.
- Ham veri ~17,5 GB, split dosyaları (`splits_v2/`) ~2,8 GB'tır. **Bunları git'e commit etmeyin** (bkz. `.gitignore`).

---

## 6. Nasıl yeniden üretilir

**Ortam:** Python 3.10, `numpy 2.2.6`, `pandas 2.3.2`, `pyarrow 21.0.0`, `matplotlib 3.10.5` (yalnız grafikler için). Tüm komutlar **proje kökünden** çalıştırılır (göreli yollar kullanılır). Yaklaşık 20 GB boş disk ve mümkünse ≥ 8 GB RAM önerilir.

### 6.1 Ham veri (`data/` altına)

| Klasör | Dosya | Kaynak |
|---|---|---|
| `data/music4all_onion/` | `userid_trackid_count.tsv.bz2`, `userid_trackid_timestamp.tsv.bz2`, `README.md`, `id_genres_tf-idf.tsv.bz2`, `id_tags_tf-idf.tsv.bz2`, `id_musicnn.tsv.bz2`, `id_mfcc_stats.tsv.bz2`, `id_gems.tsv.bz2`, `id_chroma_bow.tsv.bz2`, `id_vad_bow.tsv.bz2`, `id_essentia.tsv.bz2`, `id_lyrics_sentiment_functionals.tsv.bz2`, `id_lyrics_tf-idf.tsv.bz2`, `processed_lyrics.tar.gz` | `https://zenodo.org/api/records/15394646/files/<dosya>/content` |
| `data/lfm_beyms/` | `LFM-BeyMS.zip` (3.256.927.777 bayt; MD5 `009f9e2104ce7566425de55060751b7b`) → **`data/lfm_beyms/extracted/` içine açılır** | `https://zenodo.org/api/records/3784765/files/LFM-BeyMS.zip/content` (DOI'deki `3784764` kavram kaydıdır, dosya `3784765`'tedir; `3784764` adresi 404 verir) |
| `data/yambda/` | `listens.parquet` (369.110.332 bayt) | `https://huggingface.co/datasets/yandex/yambda/resolve/4dcfdd370180347ac75f6ece07d76cac196e3da4/flat/50m/listens.parquet` |

Örnek (Windows `curl.exe`; kesilen indirmeyi `-C -` ile sürdürebilirsiniz):
```
curl.exe -L -o data/music4all_onion/userid_trackid_count.tsv.bz2 "https://zenodo.org/api/records/15394646/files/userid_trackid_count.tsv.bz2/content"
```
Zip açıldıktan sonra silinebilir (bu projede silindi). Beklenen yapı: `data/lfm_beyms/extracted/LFM-BeyMS/{dataset,creation,README.md}`.

### 6.2 Script sırası

| Adım | Komut | Girdi | Çıktı |
|---|---|---|---|
| 1 | `python analyze_yambda.py` | `data/yambda/listens.parquet` | `results_yambda.json` |
| 2 | `python analyze_lfm.py` | `data/lfm_beyms/extracted/...` | `results_lfm.json` |
| 3 | `python analyze_m4a_count.py` | `userid_trackid_count.tsv.bz2` | `results_m4a_count.json`, `m4a_tracks_in_count.csv` |
| 4 | `python analyze_m4a_ts.py` | `userid_trackid_timestamp.tsv.bz2` | `results_m4a_ts.json`, `m4a_tracks_in_ts.csv` |
| 5 | `python m4a_ts_dates.py` | `userid_trackid_timestamp.tsv.bz2` | `results_m4a_dates.json` |
| 6 | `python coverage_m4a.py` | adım 3 ve 4'ün `.csv`'leri + feature dosyaları | `results_m4a_coverage.json` |
| 7 | `python prep_m4a.py` | `userid_trackid_timestamp.tsv.bz2` | `tmp_m4a/{u,i,t}.npy`, `tmp_m4a/tracks.csv` (~3 GB geçici) |
| 8 | `python make_splits_v2.py yambda` / `lfm` / `m4a` | adım 7 (yalnız `m4a` için) | `splits_v2/*.parquet`, `results_v2_<ds>.json` |
| 9 | `python density_and_longtail_v2.py` (henüz repo'da değil) | `splits_v2/` | `results_v2_density.json`, `figures/longtail_*.png` |

Notlar:
- `analysis_common.py` analiz scriptleri tarafından `import` edilir.
- `split_eval.py`, `make_splits.py` ve bunların `results_split_*` / `results_final_split_*` çıktıları **eski (sızıntılı) pipeline**'a aittir; kullanılmaz.
- `make_splits_v2.py`'nin `m4a` modu `tmp_m4a/` klasörünü ister; işiniz bitince silebilirsiniz.
- `prep_m4a.py` içinde toplam satır sayısı `N = 252_984_396` sabit yazılıdır (bu dosya sürümü için); farklı sürümde değiştirin.
- Adım 6, adım 3 ve 4'ün `.csv` çıktıları olmadan çalışmaz.
- Music4All adımları (4, 5, 7) 253M satırı bz2'den okuduğu için uzun sürer.

---

## 7. Kullanılan kaynaklar/dosyalar

| Kod dosyası | Ürettiği sonuç dosyası | Ne içerir |
|---|---|---|
| `analysis_common.py` | (yardımcı modül) | `basic_stats`, `kcore`, `unique_pairs`, `describe` |
| `analyze_yambda.py` | `results_yambda.json` | Yambda temel sayılar, dağılımlar, zaman, k-core 3/5/10 |
| `analyze_lfm.py` | `results_lfm.json` | LFM-BeyMS temel sayılar, k-core, content feature kapsamı |
| `analyze_m4a_count.py` | `results_m4a_count.json`, `m4a_tracks_in_count.csv` | Music4All count dosyası analizi, track listesi |
| `analyze_m4a_ts.py` | `results_m4a_ts.json`, `m4a_tracks_in_ts.csv` | Music4All timestamp dosyası analizi (olay bazlı), track listesi |
| `m4a_ts_dates.py` | `results_m4a_dates.json` | 1970 kaydı sayımı, gerçek min/max tarih, yıllık dağılım |
| `coverage_m4a.py` | `results_m4a_coverage.json` | Music4All feature dosyası kapsama oranları |
| `prep_m4a.py` | `tmp_m4a/*` (geçici) | Music4All timestamp dosyasını `int32` dizilere çevirir |
| `make_splits_v2.py` | `results_v2_yambda.json`, `results_v2_lfm_beyms.json`, `results_v2_music4all_onion.json`, `splits_v2/*.parquet` | Geçerli split: test → validation → yalnız train'de k=5 → temizlik |
| `density_and_longtail_v2.py` (henüz repo'da değil) | `results_v2_density.json`, `figures/longtail_*.png` | Density/sparsity ve long-tail grafikleri |
| `split_eval.py`, `make_splits.py` | `results_split_*.json`, `results_final_split_*.json` | **Eski pipeline (kullanılmaz)** |

`m4a_*.out` / `m4a_*.err` / `prep_m4a.*` dosyaları çalıştırma sırasındaki log çıktılarıdır, sonuç değildir.
