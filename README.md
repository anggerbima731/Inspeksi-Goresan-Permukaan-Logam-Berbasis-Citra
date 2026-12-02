# Inspeksi Goresan Permukaan Logam Berbasis Citra

Tugas Matematika 3 — D4 Teknik Elektronika, Politeknik Elektronika Negeri Surabaya (PENS).
Penulis: Angger Bima Wicaksono

Sistem inspeksi visual sederhana yang menentukan apakah foto permukaan logam memiliki goresan, menandai lokasinya,
dan menghitung luas area goresan. Metode: **Canny + HOG + Support Vector Machine (SVM)**, disajikan lewat dashboard Streamlit.
Data: **MVTec AD**, kategori `metal_nut` (kelas `good` dan `scratch`).

**Link dashboard:** [Buka dashboard Streamlit](https://inspeksi-goresan-permukaan-logam-berbasis-citra.streamlit.app/)

## Alur sistem
1. Unggah citra → grayscale, resize 256×256, normalisasi min-max
2. Filter Gaussian
3. Gradien Sobel dan tepi Canny
4. Fitur HOG (dari citra dan dari peta tepi Canny)
5. SVM menentukan bagus atau bergores (perbandingan fitur × kernel × C dengan cross-validation)
6. Bila bergores: SVM tingkat patch membuat heatmap dan mask, lalu area goresan dihitung (% area objek)
7. Hasil ditampilkan di dashboard

Fitur dashboard: sumber citra bisa **unggah file atau kamera** (foto HP diputar otomatis sesuai EXIF), slider
**ambang heatmap** untuk mengatur sensitivitas mask, unduh **mask PNG** dan **ringkasan CSV**, serta histori
pengujian per sesi (aman untuk Streamlit Cloud). Hasil analisis di-cache per citra agar tidak dihitung ulang.

## Struktur repositori
| Berkas | Fungsi |
|---|---|
| `config.py` | Parameter (path dataset, ukuran citra, HOG, Canny, SVM) |
| `pipeline.py` | Fungsi tiap tahap pemrosesan |
| `01_siapkan_data.py` | Cek struktur dataset dan jumlah citra |
| `02_latih_evaluasi.py` | Cross-validation, confusion matrix, metrik, Dice/IoU, simpan model |
| `03_hitung_tangan.py` | Hitungan matematika tahap demi tahap beserta verifikasinya |
| `04_visual_pipeline.py` | Gambar panel tahapan pipeline |
| `05_evaluasi_lokalisasi.py` | Evaluasi lokalisasi model final (in-sample) + pembanding CV, tulis `segmentasi_final.csv` |
| `ambil_patch.py` | Mengambil patch 3×3 nyata untuk hitungan tangan |
| `app.py` | Dashboard Streamlit |
| `hasil/` | Keluaran evaluasi dan model terlatih (`model.joblib`) |

## Cara menjalankan (Windows, Command Prompt)
```bat
git clone https://github.com/USERNAME/NAMA-REPO.git
cd NAMA-REPO
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python -m streamlit run app.py
```
Dashboard memakai model yang sudah ada di `hasil/model.joblib`, jadi tidak perlu melatih ulang.

Untuk melatih ulang dari awal:
1. Unduh kategori **Metal Nut** dari halaman resmi MVTec AD dan ekstrak (hasilnya folder `metal_nut` berisi `train`, `test`, `ground_truth`).
2. Ubah `DATA_ROOT` di `config.py` menjadi folder yang *berisi* `metal_nut`.
3. Jalankan `python 01_siapkan_data.py`, lalu `python 02_latih_evaluasi.py`.

## Dataset dan lisensi
Dataset **tidak** disertakan di repositori ini. Unduh dari halaman resmi:
https://www.mvtec.com/research-teaching/datasets/mvtec-ad

MVTec AD dirilis dengan lisensi CC BY-NC-SA 4.0 (non-komersial, wajib atribusi). Rujukan: Bergmann dkk., CVPR 2019.

## Keterbatasan
Sistem ini prototipe indikatif pada dataset MVTec AD, bukan sertifikasi alat. Model dilatih pada citra mur logam dengan latar polos,
sehingga tidak berlaku untuk jenis objek atau kondisi pencahayaan lain. Jumlah citra goresan kecil (±23), sehingga angka evaluasi
bersifat indikatif.

Catatan kejujuran evaluasi:
- **Klasifikasi** dilaporkan dari stratified 5-fold CV (`hasil/cv_tabel.csv`, `hasil/metrics.json`).
- **Lokalisasi** punya dua angka yang harus dibaca terpisah: 5-fold CV di `hasil/segmentasi.csv` adalah estimasi generalisasi
  yang jujur (patch-SVM per fold hanya belajar dari ±18 citra goresan sehingga tidak stabil), sedangkan `hasil/segmentasi_final.csv`
  berasal dari model final yang dilatih **semua** citra sehingga bersifat **in-sample** (optimistis, sama dengan yang dipakai dashboard).
- Karena semua 23 citra `scratch` dipakai melatih model final, prediksi dashboard pada citra tersebut bersifat in-sample.
  Kelas `good` masih punya banyak citra yang tidak dipakai dan bisa dipakai untuk demo yang lebih jujur.
