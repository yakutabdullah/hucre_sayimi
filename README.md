# Klasik Görüntü İşleme ile Hücre Segmentasyonu, Sayımı ve Zamansal Analizi

Görüntü İşleme dersi yüksek lisans ara sınav projesi. Fluo-N2DH-GOWT1 floresan
mikroskopi sekanslarında hücreler **yalnızca klasik yöntemlerle** (yoğunluk
dönüşümleri, uzamsal filtreler, eşikleme, morfoloji, distance transform +
watershed, bağlı bileşen etiketleme) segmente edilip sayılır. Yöntemler
geliştirme kümesinde kontrollü deneylerle karşılaştırılır, aday pipeline'lar
doğrulama kümesinde seçilir ve seçilen pipeline kilitlendikten sonra bağımsız
test karelerinde değerlendirilir.

## Veri seti

* Cell Tracking Challenge – **Fluo-N2DH-GOWT1** (eğitim arşivi)
* Sayfa: <https://celltrackingchallenge.net/2d-datasets/>
* İndirme: <https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip>
* Arşivi `data/` klasörüne açın: `data/Fluo-N2DH-GOWT1/{01,02,01_GT,02_GT,...}`
  (alternatif: `DATA_ROOT=/yol/Fluo-N2DH-GOWT1` ortam değişkeni ya da depo ile
  aynı klasörde `../Fluo-N2DH-GOWT1`).
* Veri seti görüntüleri ve maskeleri bu depoya **yüklenmez** (`.gitignore`).

## Tekrarlanabilirlik

* **Random seed:** son 5 hane `09003` + 2026 = **11029** (`src/config.py`)
* Seçim: `numpy.random.default_rng(11029)`; koşullar sağlanmazsa aynı RNG
  akışından yeniden çekilir (deneme sayısı `selected_frames.csv` içinde).
* Geliştirme 10 kare + doğrulama 5 kare (Seq 01, gruplar arası ≥ 5 kare
  boşluk), test 3 × 5 ardışık kare (Seq 02, bloklar arası ≥ 5 kare boşluk).
* Referans sayı: `XX_GT/TRA/man_trackTTT.tif` içindeki sıfır dışı benzersiz
  etiket sayısı.

## Kurulum

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Google Colab: `main.ipynb` içindeki ilk hücrenin yorumlarını kaldırın
(repo klonlama, `pip install`, veri indirme).

## Çalıştırma sırası

Jupyter: `main.ipynb` hücrelerini yukarıdan aşağıya çalıştırın. Komut satırı:

| Adım | Komut | Çıktı |
|---|---|---|
| 1 | `python run_all.py select` | `selected_frames.csv` |
| 2 | `python run_all.py dev` | `experiments.csv`, `results/experiments_per_frame.csv` |
| 3 | `python run_all.py validate` | `validation_results.csv`, `final_pipeline.json` |
| 4 | `python run_all.py lock` | `test_predictions_locked.csv` (**referans okunmaz**) |
| – | `git commit` (ayrı kilit commit'i) | |
| 5 | `python run_all.py evaluate` | `test_results.csv`, `test_summary.csv`, `temporal_analysis.csv`, `validation_vs_test.csv`, `figures_public/fig5_temporal_counts.png` |
| 5b | `python -m src.error_analysis` | `error_analysis.csv` |
| 6 | `python run_all.py figures` | `figures_public/*.png`, `figures/*.png` |

`final_pipeline.json` ve `test_predictions_locked.csv` mevcutsa yeniden
yazılmaz; test referansları bu iki dosya yokken okunamaz
(`src/references.py`).

## Pipeline özeti

Aşama sırası: yoğunluk dönüşümü → uzamsal filtre → segmentasyon → morfoloji →
nesne ayırma → minimum alan filtresi → bağlı bileşen sayımı.

* **Baseline:** gri seviye → Otsu → CCL; minimum alan eşiği geliştirme
  kümesinde {0, 10, 20, 50, 100, 200} ızgarasından seçildi.
* **Nihai pipeline:** ayrıntılar `final_pipeline.json` ve raporun Şekil 1'inde.
  Histogram eşitleme → Gaussian 15×15 → Otsu → closing 9×9 → distance
  transform + watershed (yerel maksimum işaretçileri, min_distance = 20) →
  alan < 300 px nesnelerin silinmesi → sayım.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `src/config.py` | seed, yollar, veri grubu boyutları |
| `src/data_selection.py` | seed tabanlı kare seçimi |
| `src/pipeline.py` | tüm görüntü işleme işlemleri |
| `src/references.py` | referans sayıları (test kilidi dahil) ve metrikler |
| `src/experiments.py` | baseline + E01–E46 kontrollü deneyler |
| `src/validation.py` | 4 aday pipeline, doğrulama ve nihai seçim |
| `src/lock_test.py` | kilitli test tahminleri |
| `src/evaluate_test.py` | test metrikleri ve zamansal analiz |
| `src/figures.py` | rapor şekilleri |
| `src/error_analysis.py` | kilit sonrası hata ayrıştırması (kaçırılan/birleşik/fazla) |
| `report/make_report.py` | teknik rapor taslağını (DOCX) sonuçlardan üretir |
| `selected_frames.csv` | seçilen kareler, gruplar, seed |
| `experiments.csv` | 47 deneyin yöntem/parametre/MAE/RMSE/Bias/süre tablosu |
| `validation_results.csv` | aday pipeline doğrulama sonuçları |
| `final_pipeline.json` | nihai pipeline + baseline konfigürasyonu |
| `test_predictions_locked.csv` | test referansları okunmadan kaydedilen tahminler |
| `test_results.csv` | kare bazında gerçek/tahmin/hata |
| `test_summary.csv` | MAE, RMSE, Bias, Exact-count Accuracy, süre |
| `error_analysis.csv` | TRA işaretçisi bazında hata bileşenleri |
| `temporal_analysis.csv` | test bloklarında ardışık sayım değişimleri |
| `dataset_stats.csv` | veri seti yoğunluk istatistikleri |
| `figures_public/` | veri setini içermeyen grafikler |

Metrikler: MAE, RMSE, Bias (ortalama işaretli hata, tahmin − gerçek),
Exact-count Accuracy (tam doğru sayım oranı), görüntü başına ortalama süre
(tek iş parçacığı, 3 tekrarın medyanı). Yeniden çalıştırıldığında sayımlar ve hatalar birebir aynı çıkar; yalnızca süre ölçümleri makineye göre değişir.
