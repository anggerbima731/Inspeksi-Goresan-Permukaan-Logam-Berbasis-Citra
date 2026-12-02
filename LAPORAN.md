# Laporan Singkat — Inspeksi Goresan Permukaan Logam Berbasis Citra

**Tugas Matematika 3 — D4 Teknik Elektronika, Politeknik Elektronika Negeri Surabaya (PENS)**
Penulis: Angger Bima Wicaksono
Metode: **Canny + HOG + Support Vector Machine (SVM)**, dashboard Streamlit.
Dataset: **MVTec AD**, kategori `metal_nut`, kelas `good` dan `scratch`.
Dashboard: https://inspeksi-goresan-permukaan-logam-berbasis-citra.streamlit.app/

---

## 1. Rumusan dan tujuan
Membuat sistem inspeksi visual yang menentukan apakah sebuah citra permukaan logam **terindikasi bergores**,
menandai lokasi goresan, dan menghitung luas area goresan relatif terhadap objek. Sistem menerima citra,
mengolahnya secara matematis, lalu menampilkan hasil analitik pada dashboard. Ini prototipe indikatif untuk
inspeksi mutu, **bukan** diagnosis kondisi fisik atau sertifikasi alat.

## 2. Dataset dan pembagian data
- Sumber: MVTec AD kategori `metal_nut` (Bergmann dkk., CVPR 2019).
- Lisensi: **CC BY-NC-SA 4.0** (non-komersial, wajib atribusi, share-alike).
- Jumlah citra: `train/good` 220, `test/good` 22, `test/scratch` 23, `ground_truth/scratch` 23.
- MVTec hanya menyediakan citra bagus di `train`; cacat hanya di `test`. Karena SVM butuh dua kelas, split
  dibentuk sendiri: kelas **bagus** = `train/good` + `test/good` yang disubsampel, kelas **goresan** =
  `test/scratch`. Dengan `GOOD_PER_SCRATCH = 1.0` dipakai **23 bagus + 23 goresan = 46 citra**.
- Evaluasi memakai **stratified 5-fold cross-validation** (semua citra terpakai), augmentasi rotasi
  0/90/180/270 hanya pada data latih tiap fold.

## 3. Metode dan konsep Matematika 3
Alur: grayscale → resize 256×256 → normalisasi min-max → Gaussian → Sobel → Canny → HOG (citra + peta tepi) → SVM.

| Tahap | Rumus / konsep | Kode |
|---|---|---|
| Grayscale & normalisasi | `Y = 0.299R + 0.587G + 0.114B`; `f' = (f − f_min)/(f_max − f_min)` | `pipeline.to_gray_resized`, `normalize` |
| Resize / sampling | area-averaging saat mengecil, bilinear saat membesar; Nyquist: lebar goresan × skala ≥ 2 | `to_gray_resized` |
| Filter Gaussian | `G = e^{−(x²+y²)/(2σ²)}/(2πσ²)`, konvolusi `Σ w·f` | `gaussian` |
| Sobel & Canny | `|G| = √(Gx²+Gy²)`, `θ = arctan(Gy/Gx)`, non-maximum suppression, ambang ganda + histeresis | `sobel`, `canny` |
| HOG | histogram 9 bin (0–180°), normalisasi L2 blok `v/√(‖v‖²+ε²)` | `hog_vec`, `extract_features` |
| SVM | `min ½‖w‖² + CΣξ`, syarat `y(w·x+b) ≥ 1−ξ`, margin `2/‖w‖`, kernel linear/RBF | `SVC` di `02` |
| Evaluasi | akurasi, presisi, recall, F1, AUC dari confusion matrix; Dice & IoU | `02`, `pipeline.dice_iou` |
| Area goresan | `% area = piksel goresan / piksel objek × 100` | `area_percent` |
| ADC & DFT (penjelas) | `Δ = V_fs/2^N`, SNR `≈ 6.02N + 1.76 dB`, `X[k] = Σ x[n] e^{−j2πkn/N}`, Parseval | `03_hitung_tangan.py` bagian 8 |

Dimensi fitur HOG per citra 256×256: **8100** (citra), **8100** (peta Canny), **16200** (gabungan).
Bagian ADC/DFT bersifat analisis penjelas (bukan masukan classifier): menjelaskan mengapa resize memakai
area-averaging, mengapa σ Gaussian dijaga kecil, dan menghubungkan citra dengan sensor kamera.

## 4. Hasil

### 4.1 Klasifikasi (5-fold CV)
Perbandingan 9 konfigurasi (fitur × kernel × C) ada di `hasil/cv_tabel.csv`. Konfigurasi terbaik:
**fitur tepi Canny, kernel linear, C = 1** — dipilih berdasarkan F1 lalu AUC.

| Metrik | Nilai |
|---|---|
| TP / FN / FP / TN | 18 / 5 / 5 / 18 (n = 46) |
| Akurasi | 0.783 |
| Presisi | 0.783 |
| Recall | 0.783 |
| F1 | 0.783 |
| AUC | 0.871 |

Confusion matrix: `hasil/confusion_matrix.png`. Ringkasnya: dari 23 goresan, 18 terdeteksi; dari 23 bagus,
18 benar. Konfigurasi gabungan (citra+tepi) mencapai F1 sama (0.783) tetapi AUC lebih rendah (0.834),
sehingga fitur tepi saja lebih dipilih. Ini menunjukkan kontribusi Canny: tepi goresan adalah isyarat utama.

### 4.2 Lokalisasi goresan (Dice/IoU)
Ada dua skema evaluasi yang **harus dibaca terpisah**:

| Skema | Canny saja (Dice / IoU) | Canny + patch-SVM (Dice / IoU) | Sifat |
|---|---|---|---|
| 5-fold CV (`hasil/segmentasi.csv`) | 0.258 / 0.154 | 0.034 / 0.024 (16/23 mask kosong) | estimasi generalisasi **jujur** |
| Model final (`hasil/segmentasi_final.csv`) | 0.258 / 0.154 | 0.418 / 0.276 (0/23 kosong) | **in-sample** (optimistis, dipakai dashboard) |

Area ground truth rata-rata 14.1% dari objek; Canny-saja 41.7% (membengkak); model final 20.1%.
Tafsir jujur: patch-SVM membutuhkan data latih goresan yang cukup. Pada CV hanya ±18 citra goresan per fold,
sehingga hasilnya tidak stabil. Model final yang dilatih semua 23 citra tampak lebih baik, tetapi karena
**in-sample** angka itu tidak boleh diklaim sebagai akurasi generalisasi.

## 5. Dashboard (Streamlit)
Lima tab: (1) Citra asli vs proses (grayscale, Gaussian, Sobel, Canny), (2) Prediksi + skor SVM `f(x)=w·x+b`,
(3) Area goresan (mask + heatmap patch-SVM + tombol simpan histori), (4) Confusion matrix + metrik + tabel
perbandingan konfigurasi, (5) Histori pengujian (unduh CSV). Model dimuat dari `hasil/model.joblib`.

## 6. Keterbatasan dan catatan kejujuran
- Dataset kecil (±23 citra goresan). Satu citra salah ≈ 2% perubahan akurasi; angka bersifat indikatif.
- Konfigurasi terbaik dipilih dari CV yang sama dengan yang dilaporkan, sehingga sedikit optimistis.
- Model final dilatih pada semua citra, jadi prediksi dashboard pada 23 citra `scratch` bersifat in-sample.
  Kelas `good` masih banyak yang tidak dipakai dan dapat dipakai untuk demo yang lebih jujur.
- Hanya berlaku untuk objek/bidikan `metal_nut` dengan latar polos; tidak umum untuk kondisi lain.
- Area goresan dinyatakan dalam piksel/persen, bukan mm², karena MVTec tidak menyediakan skala fisik.
- Sistem menandai citra yang **terindikasi** bergores berdasarkan label dataset, bukan diagnosis fisik.

## 7. Kesimpulan
Sistem berhasil menerapkan konsep Matematika 3 (normalisasi, konvolusi Gaussian, gradien Sobel/Canny,
HOG, SVM, metrik evaluasi, Dice/IoU, sampling/DFT) dalam pipeline inspeksi goresan yang utuh dan dapat
didemokan lewat dashboard. Klasifikasi mencapai F1 0.783 (AUC 0.871) pada CV indikatif 46 citra.
Lokalisasi patch-SVM menjanjikan pada model final, tetapi estimasi generalisasinya masih lemah karena
data goresan sangat sedikit — keterbatasan ini dilaporkan apa adanya.

## 8. Referensi
1. P. Bergmann, M. Fauser, D. Sattlegger, C. Steger. *MVTec AD — A Comprehensive Real-World Dataset for
   Unsupervised Anomaly Detection.* CVPR 2019.
2. MVTec AD dataset, https://www.mvtec.com/research-teaching/datasets/mvtec-ad (CC BY-NC-SA 4.0).
3. N. Dalal, B. Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005.
4. J. Canny. *A Computational Approach to Edge Detection.* IEEE TPAMI, 1986.
5. C. Cortes, V. Vapnik. *Support-Vector Networks.* Machine Learning, 1995.

## 9. Lampiran — berkas dan cara menjalankan
| Berkas | Fungsi |
|---|---|
| `01_siapkan_data.py` | Cek struktur dataset + tulis `hasil/manifest.csv` |
| `02_latih_evaluasi.py` | CV, tabel perbandingan, confusion matrix, metrik, Dice/IoU CV, simpan model |
| `03_hitung_tangan.py` | Hitungan matematika tahap demi tahap + verifikasi terhadap library |
| `04_visual_pipeline.py` | Panel visual tahapan pipeline (`hasil/pipeline_*.png`) |
| `05_evaluasi_lokalisasi.py` | Evaluasi lokalisasi model final (in-sample) → `hasil/segmentasi_final.csv` |
| `app.py` | Dashboard Streamlit |

```bat
.venv\Scripts\activate.bat
python 01_siapkan_data.py
python 02_latih_evaluasi.py
python 03_hitung_tangan.py
python 04_visual_pipeline.py
python 05_evaluasi_lokalisasi.py
python -m streamlit run app.py
```
