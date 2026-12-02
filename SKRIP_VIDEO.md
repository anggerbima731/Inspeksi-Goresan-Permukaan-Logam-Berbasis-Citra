# Skrip Video 5 Menit — Inspeksi Goresan Permukaan Logam Berbasis Citra

Target durasi **5:00** (300 detik). Pola tiap bagian matematika: **tampilkan rumus → hitung tangan di patch
kecil → tunjukkan program memberi angka yang sama** (`03_hitung_tangan.py`).

> Angka di bawah adalah contoh dari `03_hitung_tangan.py`. Jika kamu mengganti `PATCH` lewat `ambil_patch.py`,
> angka grayscale/normalisasi/Gaussian/Sobel/θ ikut berubah mengikuti output program — tetap sebutkan apa adanya.

| Waktu | Durasi | Isi | Rubrik |
|---|---|---|---|
| 0:00–0:20 | 20s | Pembuka: judul, identitas, masalah | Demo 5% |
| 0:20–0:50 | 30s | Relevansi elektronika + alur sistem | Relevansi 15% |
| 0:50–1:15 | 25s | Dataset & split | Data 20% |
| 1:15–2:30 | 75s | Matematika inti A: grayscale, normalisasi, Gaussian, Sobel/Canny | Matematika 25% |
| 2:30–3:05 | 35s | Matematika inti B: HOG + SVM | Matematika 25% |
| 3:05–3:30 | 25s | Evaluasi: tabel konfigurasi, metrik, Dice/IoU | Data 20% |
| 3:30–4:15 | 45s | Demo dashboard | Dashboard 20% |
| 4:15–4:40 | 25s | Sampling/ADC + DFT (konsep penjelas) | Matematika + Elektronika |
| 4:40–5:00 | 20s | Kesimpulan, keterbatasan, penutup | Interpretasi 15% |

---

## 0:00–0:20 — Pembuka (20s)
**Visual:** slide judul + foto mur logam bergores.
**Narasi:**
> "Assalamualaikum. Saya Angger Bima Wicaksono, D4 Teknik Elektronika PENS. Tugas Matematika 3 saya:
> inspeksi goresan permukaan logam berbasis citra, memakai Canny, HOG, dan SVM, dengan dashboard Streamlit.
> Tujuannya menentukan apakah citra terindikasi bergores, lalu menandai lokasi dan luas goresannya."

## 0:20–0:50 — Relevansi elektronika + alur (30s)
**Visual:** satu slide alur: Citra → Grayscale → Normalisasi → Gaussian → Sobel/Canny → HOG → SVM → Dashboard.
**Narasi:**
> "Di industri elektronika, inspeksi mutu permukaan logam masih banyak dilakukan manual dan tidak konsisten.
> Kamera adalah sensor: cahaya diubah menjadi tegangan, lalu oleh **ADC** dikuantisasi menjadi piksel digital.
> Sistem ini ringan, cocok untuk perangkat tepi. Alurnya: citra diolah menjadi fitur, lalu diklasifikasi SVM,
> dan hasilnya ditampilkan di dashboard."

## 0:50–1:15 — Dataset (25s)
**Visual:** tabel jumlah citra MVTec AD `metal_nut`.
**Narasi:**
> "Dataset MVTec AD kategori metal_nut, lisensi CC BY-NC-SA 4.0, atribusi Bergmann dkk. CVPR 2019.
> Citra bagus: 220 latih dan 22 uji. Citra goresan: 23 uji dengan 23 mask ground truth.
> Karena MVTec hanya memberi citra bagus di folder latih, saya membentuk split sendiri: 23 bagus dan
> 23 goresan, total 46 citra, dievaluasi dengan stratified 5-fold cross-validation."

## 1:15–2:30 — Matematika inti A (75s)
**Visual:** kertas/tablet + layar output `03_hitung_tangan.py` berdampingan.

**1) Grayscale & normalisasi min-max (0:20)**
> "Grayscale: Y = 0.299R + 0.587G + 0.114B. Untuk R=200, G=120, B=40: 0,299×200 + 0,587×120 + 0,114×40
> sama dengan 134,8. Lalu normalisasi min-max: f aksen = (f − f_min)/(f_max − f_min), memetakan intensitas ke 0–1."

**2) Resize (0:10)**
> "Citra di-resize ke 256×256. Saat mengecil saya pakai area-averaging — ini low-pass untuk mencegah aliasing,
> sesuai teorema Nyquist: lebar goresan setelah resize harus minimal 2 piksel."

**3) Filter Gaussian (0:20)**
> "Filter Gaussian: G = e pangkat −(x²+y²)/(2σ²), dibagi 2πσ². Kernel 3×3 dengan σ=1 dinormalisasi agar
> jumlahnya 1. Konvolusi di piksel tengah: jumlah bobot kali piksel. Program OpenCV memberi angka yang sama —
> itu bukti hitungan tangan saya benar."

**4) Sobel & Canny (0:25)**
> "Sobel: Gx = jumlah Kx kali patch, Gy = jumlah Ky kali patch. Magnitudo |G| = akar dari Gx²+Gy²,
> arah θ = arctan(Gy/Gx). Canny menambahkan non-maximum suppression: piksel dipertahankan hanya jika
> magnitudonya lebih besar dari dua tetangga searah gradien. Lalu ambang ganda T_low dan T_high dengan
> histeresis: tepi kuat dipertahankan, kandidat dipertahankan hanya jika bersambung ke tepi kuat."

## 2:30–3:05 — Matematika inti B: HOG + SVM (35s)
**Visual:** sel HOG 8×8, histogram 9 bin; sketsa margin SVM.
**Narasi:**
> "HOG: tiap sel dihitung gradiennya, sudut 0–180 derajat dibagi 9 bin, lalu histogram dinormalisasi L2:
> v aksen = v dibagi akar dari jumlah v² tambah epsilon². Dengan citra 256 dan sel 16, didapat 8100 fitur;
> HOG citra dan HOG peta Canny digabung menjadi 16200 fitur.
> SVM mencari bidang pemisah dengan margin terbesar: minimumkan setengah norma w kuadrat ditambah C kali
> jumlah xi, dengan syarat y(w·x+b) ≥ 1 − xi. Contoh 2D, support vector (1,1) dan (3,3) memberi w=(0,5; 0,5)
> dan b=−2, margin 2/||w|| = 2,83. Untuk x=(4,2), f(x)=1,0, jadi kelas positif. Kernel RBF:
> K = e pangkat −gamma norma x−x' kuadrat."

## 3:05–3:30 — Evaluasi (25s)
**Visual:** `cv_tabel.csv` + `confusion_matrix.png` + angka Dice/IoU.
**Narasi:**
> "Saya membandingkan 9 konfigurasi: fitur citra, fitur tepi, gabungan, dikali kernel linear dan RBF, C=1 dan 10.
> Terbaik: fitur tepi Canny, kernel linear, C=1. Confusion matrix: TP 18, FN 5, FP 5, TN 18.
> Akurasi, presisi, recall, F1 semuanya 0,783; AUC 0,871. Untuk lokalisasi, Dice Canny-saja 0,258.
> Patch-SVM pada cross-validation hanya 0,034 karena tiap fold hanya belajar sekitar 18 citra goresan;
> pada model final yang dilatih semua citra menjadi 0,418, tetapi itu in-sample. Saya laporkan apa adanya."

## 3:30–4:15 — Demo dashboard (45s)
**Visual:** rekam layar Streamlit.
**Narasi (sambil klik):**
> "Ini dashboard-nya. Saya unggah citra goresan. Tab pertama: citra asli, hasil normalisasi dan Gaussian,
> magnitudo Sobel, dan tepi Canny beserta nilai ambangnya. Tab prediksi: skor SVM f(x) sama dengan w·x+b;
> positif berarti goresan. Tab area goresan: mask merah dan heatmap skor patch-SVM, plus luas area dalam
> persen dari objek. Saya simpan ke histori. Tab confusion matrix menampilkan evaluasi, dan tab histori
> bisa diunduh CSV."

## 4:15–4:40 — Sampling/ADC + DFT (25s)
**Visual:** grafik kuantisasi ADC + tabel DFT 4 titik.
**Narasi:**
> "Dua konsep tambahan. ADC 8-bit: 2 pangkat 8 sama dengan 256 level, langkah Δ = Vfs/256 ≈ 3,9 mV,
> galat maksimum Δ/2 ≈ 1,95 mV, SNR ≈ 6,02N + 1,76 = 49,9 dB. DFT: X[k] = jumlah x[n] e pangkat −j2πkn/N.
> Untuk profil 4 titik yang memotong goresan, hasil DFT menunjukkan lonjakan sempit punya energi di semua
> frekuensi. Ini menjelaskan mengapa resize memakai area-averaging dan sigma Gaussian dijaga kecil."

## 4:40–5:00 — Kesimpulan + penutup (20s)
**Visual:** slide kesimpulan + link dashboard.
**Narasi:**
> "Kesimpulan: konsep Matematika 3 — normalisasi, konvolusi Gaussian, Sobel/Canny, HOG, SVM, metrik, Dice/IoU,
> serta sampling dan DFT — berhasil diterapkan dalam pipeline inspeksi goresan yang utuh dan dapat didemokan.
> Keterbatasannya: data goresan sangat sedikit dan prediksi dashboard pada citra dataset bersifat in-sample.
> Sistem ini menandai citra yang terindikasi bergores berdasarkan label dataset, bukan diagnosis fisik.
> Terima kasih."

---

## Konsep Matematika 3 yang wajib disebut (checklist)
- [ ] Grayscale & normalisasi min-max
- [ ] Resize / sampling + Nyquist
- [ ] Konvolusi Gaussian
- [ ] Gradien Sobel + Canny (NMS, ambang ganda, histeresis)
- [ ] HOG (histogram 9 bin + normalisasi L2)
- [ ] SVM (margin, soft margin, kernel RBF)
- [ ] Confusion matrix, akurasi/presisi/recall/F1/AUC
- [ ] Dice & IoU, persen area
- [ ] ADC/kuantisasi + SNR
- [ ] DFT/Parseval + teorema konvolusi (Gaussian sebagai low-pass)

## Kalimat yang HARUS dihindari
- "Logam ini rusak / kualitas produk buruk" → ganti "citra **terindikasi** bergores berdasarkan label dataset".
- "Akurasi sistem 78% untuk semua citra" → sebut "indikatif pada 46 citra MVTec, bukan generalisasi".
- Mengklaim Dice 0,418 sebagai performa umum → sebut "in-sample, model dilatih pada citra yang sama".

## Tips rekaman & durasi
- Rekam per segmen sesuai tabel, gabungkan; jangan mengejar satu take.
- Jika melebihi 5:00, potong dari demo dashboard (3:30–4:15) atau ringkas ADC/DFT ke 15 detik.
- Jangan memotong bagian hitungan tangan (1:15–3:05) karena bobot matematika 25%.
- Tampilkan `03_hitung_tangan.py` berjalan agar terlihat angka program cocok dengan hitungan tangan.
