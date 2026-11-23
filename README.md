# Yapay Sinir Ağları - Yüksek Lisans Vize Projesi

Öğrenci no: 254312024 | Temel seed = 12024 + 2026 = **14050**

UCI Bank Marketing (`bank-additional.csv`, 4.119 gözlem) üzerinde ikili sınıflandırma (y = yes pozitif). PyTorch MLP, 6 manuel + 6 Random Search konfigürasyonu, üç katlı nested CV, Dummy ve Logistic Regression referansları, bağımsız test.

## Çalıştırma sırası
1. `pip install -r requirements.txt` (Colab'da torch, scikit-learn vb. hazırdır; `!pip install -q -r requirements.txt` yeterlidir).
2. Not defterlerini **proje kök klasöründen** sırayla çalıştırın:
   - `01_eda.ipynb`: veri doğrulama, %80/%20 stratified bölme, yalnızca geliştirme kümesinde EDA, hipotezler, konfigürasyonların dondurulması (ilk commit).
   - `02_nested_cv.ipynb`: 108 iç CV eğitimi, 6 dış kat yeniden eğitimi, referanslar, nihai seçim için 36 eğitim.
   - `03_final_test.ipynb`: 3 seed ile nihai eğitim, etiketsiz `test_predictions_locked.csv` (ayrı commit), test metrikleri, bootstrap GA, hata analizi.
3. `python tools/build_report.py` ile `report.pdf` sonuç dosyalarından yeniden üretilir.

Veri dosyası ilk çalıştırmada UCI'dan otomatik indirilir (`src/ysa.py::ensure_data`). Ham veri GitHub'a yüklenmez (`.gitignore`).
Kaynak: Moro, Rita, Cortez (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

## Klasörler
- `src/ysa.py` ortak kod (seed türetme, kat içi ön işleme, PyTorch eğitim döngüsü, metrikler, adaylar), `src/plots.py` şemalar.
- `configs/` arama uzayı, M1-M6, R1-R6, eğitim ayarları, hipotezler. `results/` tüm CSV/JSON çıktıları. `figures/` kodla üretilen grafikler.
- `tools/` not defteri ve rapor üreticileri.

## Seed politikası
`sub_seed(ad) = SHA-256(f"{14050}|{ad}")` ilk 32 bitinin 2^31-1 modu; aynı temel seed aynı alt seed'leri üretir (`results/seeds.csv`).

## Ortam
Python, torch, scikit-learn sürümleri ve cihaz bilgisi `results/environment.json` içindedir; eğitim CPU üzerinde, `torch.set_num_threads(1)` ile yapılmıştır.
