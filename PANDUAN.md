# Panduan Mat3 — Inspeksi Goresan Permukaan Logam Berbasis Citra (soal 25.38)

Spesifikasi dari lembar tugas: dataset **MVTec AD**, metode minimal **Canny + HOG + SVM**, luaran **dashboard Streamlit**
(unggah gambar, citra asli vs proses, heatmap/mask, hasil prediksi, confusion matrix, histori pengujian, area goresan).
Instruksi dosen: video harus memuat **hitungan matematikanya**, tidak sedikit.

> **Status pengujian jujur.** Kode ini sudah saya jalankan penuh pada **data sintetis** (bukan MVTec asli) dan semua
> verifikasi hitungan cocok dengan OpenCV/scikit-image/scikit-learn. Akurasi pada MVTec asli **belum diketahui** — itu
> hasil yang kamu dapat sendiri di Langkah 3. `app.py` diuji logikanya saja (Streamlit belum terpasang di lingkungan saya),
> jadi tampilan UI-nya baru terlihat saat kamu menjalankan `streamlit run app.py`.

## Isi paket

| Berkas | Fungsi |
|---|---|
| `config.py` | Semua parameter (path dataset, ukuran citra, HOG, Canny, SVM). **Edit di sini.** |
| `pipeline.py` | Fungsi tiap tahap: normalisasi, Gaussian, Sobel, Canny, HOG, patch-SVM, segmentasi, Dice/IoU |
| `make_dummy_data.py` | Data sintetis untuk uji kode sebelum dataset terunduh (jangan dilaporkan) |
| `01_siapkan_data.py` | Cek struktur folder + jumlah citra |
| `02_latih_evaluasi.py` | Cross-validation SVM, confusion matrix, metrik, evaluasi segmentasi, simpan model |
| `03_hitung_tangan.py` | **Bahan matematika video**: langkah hitung + pembuktian terhadap library |
| `04_visual_pipeline.py` | Gambar panel tahapan pipeline untuk slide/video |
| `05_evaluasi_lokalisasi.py` | Evaluasi lokalisasi model final (in-sample) + pembanding CV → `segmentasi_final.csv` |
| `app.py` | Dashboard Streamlit |

## Langkah 0 — Ketentuan dari lembar tugas (sudah kamu kirim)
Ringkasan tab **"Ketentuan dan Rubrik"**: tiap tim wajib **mengolah data, menerapkan ≥2 konsep Matematika 3,
membandingkan model/parameter, dan membuat dashboard**. Input hanya gambar (label dipakai untuk evaluasi). Keluaran:
dashboard Streamlit dengan upload, preprocessing, hasil analitik, evaluasi, dan laporan. Catatan metodologis:
**cek subset label** dataset, dan **tidak boleh mengklaim diagnosis fisik dari label anomali saja**.

| Penilaian | Bobot | Bukti yang kamu tunjukkan | Dari paket ini |
|---|---|---|---|
| Ketepatan matematika dan metode | **25%** | Hitungan tangan tiap tahap + cocok dengan program; ≥2 konsep Mat3 dinamai eksplisit | `03_hitung_tangan.py` |
| Data, validasi, eksperimen | **20%** | Pemeriksaan dataset, split buatan sendiri, CV, tabel perbandingan fitur×kernel×C, Dice/IoU | `01`, `02`, `cv_tabel.csv` |
| Dashboard dan fungsionalitas | **20%** | Upload, citra asli vs proses, heatmap/mask, prediksi, confusion matrix, histori, area goresan | `app.py` |
| Relevansi elektronika | 15% | Inspeksi visual mutu produksi elektronik/logam; sensor kamera + ADC; ringan untuk perangkat tepi | bagian 8 di `03` + narasi |
| Interpretasi dan dokumentasi | 15% | Tafsir hasil, keterbatasan, README/dokumen langkah | `hasil/`, panduan ini |
| Demo/presentasi | 5% | Video rapi, urut | Langkah 7 |

**≥2 konsep Matematika 3** (dari daftar "materi yang sah"): *fitur citra* (Gaussian, Sobel/Canny, HOG), *klasifikasi*
(SVM), *evaluasi* (confusion matrix, F1, AUC, Dice/IoU), ditambah *sampling/ADC* dan *DFT* (bagian 8 di `03`).
Sebutkan nama konsepnya satu per satu di video agar penilai tidak perlu menebak.

## Langkah 1 — Siapkan lingkungan dan uji kode (±20 menit)
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python make_dummy_data.py                # data sintetis
$env:MVTEC_ROOT="dummy_mvtec"            # arahkan program ke data sintetis
python 01_siapkan_data.py
python 02_latih_evaluasi.py
python 03_hitung_tangan.py
Remove-Item Env:MVTEC_ROOT               # WAJIB dihapus sebelum memakai data asli
```
Jika semua jalan tanpa error, lingkungan siap. Angka dari data sintetis **tidak** dipakai untuk laporan.

## Langkah 2 — Unduh dan atur MVTec AD (±30 menit)
1. Buka URL di kolom H lembar tugas (`mvtec.com/company/research/datasets/mvtec-ad`) dan unduh. Pada umumnya ada
   unduhan per kategori; kamu hanya butuh **`metal_nut`**. Halaman unduh resmi menyediakan tautan per kategori.
2. Ekstrak sehingga ada `<folder>/metal_nut/train/good`, `test/good`, `test/scratch`, `ground_truth/scratch`.
3. Edit `config.py`: `DATA_ROOT = Path(r"C:\...\mvtec_anomaly_detection")`.
4. `python 01_siapkan_data.py` → catat jumlah citra tiap folder (masuk slide "Data").

**Cek dataset (diminta tab "Dataset dan Akses": lisensi, registrasi, kelas, split)** — tulis hasilnya di dokumen/video:
- *Lisensi*: MVTec AD berlisensi **CC BY-NC-SA 4.0** (non-komersial, wajib atribusi, share-alike) menurut sumber yang saya temukan;
  konfirmasi di halaman resminya. Untuk tugas kuliah cocok; sebutkan atribusi: Bergmann dkk., CVPR 2019.
- *Registrasi*: saya tidak melihat syarat registrasi di halaman unduh resmi, tetapi cek sendiri saat kamu membukanya.
  Mirror di Hugging Face meminta login; pakai halaman resmi.
- *Kelas*: `metal_nut` punya cacat `bent`, `color`, `flip`, `scratch`; yang dipakai hanya `scratch` (subset sesuai judul).
- *Split*: `train` hanya citra bagus, cacat hanya di `test` → split dibuat sendiri (lihat di bawah).

Catatan penting: folder `train` MVTec **hanya berisi citra bagus**; cacat hanya ada di `test`. Karena SVM butuh dua kelas,
kode membentuk sendiri: kelas *bagus* = `train/good` + `test/good` (disubsampel sesuai `GOOD_PER_SCRATCH`), kelas
*goresan* = `test/scratch`. Evaluasi pakai stratified 5-fold CV, jadi data kecil (±23 goresan) tetap terpakai semua.
Alternatif kategori: `screw` (`DEFECT = "scratch_head"` atau `"scratch_neck"`).

## Langkah 3 — Latih dan evaluasi (±15 menit)
`python 02_latih_evaluasi.py` menghasilkan di `hasil/`: `cv_tabel.csv`, `metrics.json`, `confusion_matrix.png`,
`segmentasi.csv`, `model.joblib`. Yang dicatat untuk video:
- dimensi fitur (16200 pada pengaturan awal), jumlah data tiap kelas;
- tabel perbandingan **model/parameter** (wajib di rubrik): 3 jenis fitur (HOG citra / HOG peta Canny / gabungan) × linear dan RBF
  (C=1, 10) = 9 baris → pilih yang terbaik dan beri alasannya. Kolom "fitur" juga menjawab pertanyaan "apa kontribusi Canny?";
- confusion matrix + akurasi/presisi/recall/F1/AUC;
- Dice/IoU segmentasi: **Canny saja** vs **Canny + patch-SVM**. Ada dua skema dan keduanya dilaporkan terpisah:
  `02` menghasilkan `segmentasi.csv` (5-fold CV = estimasi generalisasi yang jujur; patch-SVM per fold hanya belajar dari
  ±18 citra goresan sehingga tidak stabil), sedangkan `05_evaluasi_lokalisasi.py` menghasilkan `segmentasi_final.csv`
  (model final dilatih semua citra = **in-sample**, optimistis, sama dengan yang dipakai dashboard). Jangan menukar tafsirnya.

Eksperimen tambahan yang boleh kamu bahas (ubah `config.py`, jalankan ulang): `GOOD_PER_SCRATCH`, `AUGMENT`, `IMG_SIZE`.

Cara membaca hasil dengan jujur:
- Konfigurasi terbaik dipilih dari CV yang sama dengan yang dilaporkan, jadi angkanya sedikit optimistik. Tulis "indikatif".
- Data uji sangat kecil (±46 citra): 1 citra salah ≈ 2% perubahan akurasi. Jangan klaim presisi berlebihan.
- Akurasi fitur klasik pada goresan tipis bisa sedang saja. Melaporkan apa adanya lebih baik daripada memaksakan angka bagus.

## Langkah 4 — Hitungan matematika untuk video (inti nilai)
`python 03_hitung_tangan.py` mencetak 8 bagian hitungan dan membandingkannya dengan library. Peta bahan video:

| # | Tahap | Rumus utama | Fungsi di kode |
|---|---|---|---|
| 1 | Grayscale, normalisasi, resize | Y=0,299R+0,587G+0,114B ; f'=(f−fmin)/(fmax−fmin) ; area-averaging (mengecil), bilinear (membesar) | `to_gray_resized`, `normalize` |
| 2 | Filter Gaussian | G=e^{−(x²+y²)/2σ²}/(2πσ²) ; konvolusi Σw·f | `gaussian` |
| 3 | Sobel + Canny | \|G\|=√(Gx²+Gy²) ; θ=arctan(Gy/Gx) ; NMS ; ambang ganda ; histeresis | `sobel`, `canny` |
| 4 | HOG | histogram 9 bin 0–180° ; normalisasi blok v/√(‖v‖²+ε²) ; dimensi (n−1)²·36 | `hog_vec` |
| 5 | SVM | min ½‖w‖²+CΣξ ; y(w·x+b)≥1−ξ ; margin 2/‖w‖ ; kernel RBF | `SVC` di 02 |
| 6 | Evaluasi | akurasi, presisi, recall, F1 dari confusion matrix | `02`, `03` |
| 7 | Area goresan | % area = piksel goresan/piksel objek ; Dice, IoU | `area_percent`, `dice_iou` |
| 8 | Sampling/ADC dan DFT | Δ=Vfs/2^N ; SNR≈6,02N+1,76 dB ; Nyquist lebar·s≥2 ; X[k]=Σx[n]e^{−j2πkn/N} ; Parseval ; H(f) Gaussian | bagian 8 di `03` |

Bagian 8 bersifat **analisis penjelas** (bukan masukan classifier): ia menjelaskan *mengapa* resize memakai area-averaging,
*mengapa* σ Gaussian dijaga kecil, dan menghubungkan citra dengan sensor/ADC. Katakan itu apa adanya di video.

**Ambil patch nyata dari citra goresanmu** (lebih meyakinkan daripada patch contoh). Di Python:
```python
import numpy as np, config as C, pipeline as P
from pathlib import Path
p = sorted((C.DATA_ROOT/C.CATEGORY/"test"/C.DEFECT).glob("*.png"))[0]
im, gt = P.load_gray(p), P.load_gt(p)
ys, xs = np.nonzero(gt); y, x = int(ys.mean()), int(xs.mean())   # titik di sekitar goresan
print(im[y-1:y+2, x-1:x+2])     # patch 3x3 -> tempel ke PATCH di 03_hitung_tangan.py
```
Lalu jalankan ulang `03_hitung_tangan.py`; semua angka (Gaussian, Sobel, θ) ikut berubah dan tetap diverifikasi.

Dua hal yang perlu kamu ucapkan dengan benar di video:
- **HOG di `skimage` memakai voting "hard"** (tiap piksel masuk satu bin). Makalah HOG asli membagi proporsional ke dua bin
  terdekat. Hitungan di `03` mengikuti skimage supaya cocok dengan program (selisih ~1e-8).
- Program memakai **sel HOG 16×16** pada citra 256×256; hitungan tangan memakai sel 8×8 supaya muat ditulis. Langkahnya identik.

## Langkah 5 — Gambar visual tahapan
`python 04_visual_pipeline.py` (atau beri path citra) → `hasil/pipeline_<nama>.png`: panel asli → normalisasi →
Gaussian → Sobel → Canny → HOG → heatmap → mask → ground truth. Jalankan setelah Langkah 3 agar heatmap muncul.

## Langkah 6 — Dashboard
`streamlit run app.py`. **Sumber citra:** unggah file (JPG/PNG/WEBP/BMP) atau ambil langsung dari **kamera**; foto HP
dengan EXIF orientation diputar otomatis. Tab: *Citra asli vs proses*, *Prediksi* (skor SVM f(x)=w·x+b), *Area goresan*
(mask + heatmap + **slider ambang heatmap** + unduh mask PNG/ringkasan CSV + simpan histori), *Confusion matrix*,
*Histori pengujian* (unduh CSV; histori disimpan di `session_state` selama sesi, aman untuk Streamlit Cloud).
Uji dengan 2–3 citra goresan dan 2 citra bagus **yang tidak terpakai sebagai contoh latih** bila ada
(mis. sisa `train/good` yang tidak terpilih), agar demo jujur.

Cara kerja lokalisasi: SVM kedua (patch-SVM) menilai jendela 64×64 yang digeser tiap 16 piksel (HOG citra + HOG tepi Canny).
Skor jendela dirata-rata menjadi **heatmap**; mask akhir = tepi Canny di dalam objek **dan** di daerah heatmap positif.
Tanpa patch-SVM, tepi struktur logam (alur, lubang, ulir) ikut terbaca sebagai "goresan" dan area membengkak (di data ini
area Canny-saja ±42% vs ground truth ±14%). Namun patch-SVM butuh data latih goresan yang cukup: pada 5-fold CV (latih ±18
citra) hasilnya tidak stabil (Dice 0,03; 16/23 mask kosong), sedangkan model final yang dilatih semua citra memberi Dice 0,42
(**in-sample**). Tulis kedua angka apa adanya; jangan mengklaim angka in-sample sebagai generalisasi. Jalankan
`05_evaluasi_lokalisasi.py` untuk melihat pembandingnya.

## Langkah 7 — Rekam video (susun mengikuti rubrik)
Pola setiap bagian matematika: **tampilkan rumus → hitung tangan di patch kecil → tunjukkan program memberi angka yang sama.**
Usulan kerangka, disesuaikan dengan bobot rubrik (skala ulang ke durasi yang diminta dosen):

| Porsi | Isi | Rubrik yang dilayani |
|---|---|---|
| ±8% | Masalah, mengapa penting di elektronika (inspeksi mutu, sensor kamera+ADC), alur sistem satu slide | Relevansi 15% |
| ±10% | Pemeriksaan dataset (lisensi, kelas, split buatan sendiri, jumlah citra) | Data/validasi 20% |
| ±35% | Tahap 1–4 + bagian 8: hitung tangan, bukti cocok dengan program, nama konsep Mat3 disebut | Matematika 25% |
| ±15% | SVM, tabel perbandingan model/parameter, confusion matrix, metrik, Dice/IoU | Matematika + Data |
| ±17% | Demo dashboard (unggah → proses → prediksi → heatmap/area → histori) | Dashboard 20% |
| ±10% | Tafsir hasil + keterbatasan + kesimpulan | Interpretasi 15% |
| ±5% | Pembuka dan penutup rapi | Demo 5% |

**Kalimat kesimpulan yang aman (catatan metodologis rubrik):** "Sistem menandai citra yang *terindikasi* memiliki goresan
pada permukaan, berdasarkan label dataset MVTec AD. Ini prototipe indikatif, **bukan** diagnosis kondisi fisik atau
sertifikasi alat." Hindari kalimat seperti "logam ini rusak" atau "kualitas produk buruk".

Perekaman di Windows: Xbox Game Bar (`Win+G`), OBS, atau PowerPoint → *Rekam*. Tulis hitungan tangan di kertas/tablet
atau di slide animasi; tunjukkan layar `python 03_hitung_tangan.py` untuk pembuktiannya.

## Kalau ada masalah
| Gejala | Coba |
|---|---|
| `Citra tidak ditemukan` | `DATA_ROOT` salah / struktur folder beda; jalankan `01` dan baca daftar berkasnya |
| Hasil kosong/aneh setelah pindah ke data asli | Variabel `MVTEC_ROOT` masih menunjuk data sintetis → `Remove-Item Env:MVTEC_ROOT` |
| Recall goresan rendah | Naikkan `IMG_SIZE` (mis. 384; ubah sel HOG jadi (24,24) agar dimensi tetap sama), lihat kolom "fitur" di `cv_tabel.csv`, naikkan C di `CONFIGS`, pastikan `AUGMENT=True` |
| Terlalu banyak tepi noise di Canny | Naikkan `CANNY_LOW_RATIO`/`CANNY_HIGH_RATIO` atau `GAUSS_SIGMA` |
| Mask meluas ke struktur logam | Naikkan `ROI_ERODE`; naikkan `HEAT_THR` (mis. 0,3) agar heatmap lebih ketat |
| Mask terlalu kecil / hilang | Turunkan `HEAT_THR` (mis. −0,3) atau `MIN_COMP_AREA` |
| `streamlit` tidak dikenali | `pip install streamlit`, aktifkan venv, jalankan lewat `python -m streamlit run app.py` |
| Out of memory | Kecilkan `IMG_SIZE`, atau `AUGMENT=False` |

## Checklist akhir
- [ ] Rubrik dipetakan (tabel Langkah 0); ≥2 konsep Mat3 disebut eksplisit; perbandingan model/parameter ada
- [ ] `01`–`04` jalan di data **asli** (bukan sintetis); `hasil/` terisi
- [ ] Tiap tahap punya hitungan tangan yang cocok dengan program
- [ ] Confusion matrix + metrik + Dice/IoU dari hasilmu sendiri
- [ ] Demo dashboard direkam dengan citra yang bervariasi
- [ ] Lisensi/atribusi MVTec AD, kelas yang dipakai, dan split buatan sendiri disebut
- [ ] Keterbatasan disebut di akhir video; tidak ada klaim diagnosis fisik
