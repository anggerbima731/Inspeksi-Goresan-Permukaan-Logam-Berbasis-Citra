"""Konfigurasi proyek Mat3: Inspeksi Goresan Permukaan Logam Berbasis Citra (Canny + HOG + SVM).

Ubah DATA_ROOT sesuai lokasi folder MVTec AD hasil ekstrak, ATAU set variabel lingkungan MVTEC_ROOT.
Struktur yang diharapkan:
    <DATA_ROOT>/metal_nut/train/good/*.png
    <DATA_ROOT>/metal_nut/test/good/*.png
    <DATA_ROOT>/metal_nut/test/scratch/*.png
    <DATA_ROOT>/metal_nut/ground_truth/scratch/*_mask.png
"""
import os
from pathlib import Path

DATA_ROOT = Path(r"C:\Users\angge\OneDrive\Dokumen\Materi LJ\MAT 3\W11 (Tugas Akhir)\metal_nut")
CATEGORY = "metal_nut"      # alternatif: "screw" (DEFECT: scratch_head / scratch_neck)
DEFECT = "scratch"

# --- Praproses ---
IMG_SIZE = 256              # citra di-resize ke IMG_SIZE x IMG_SIZE (goresan sangat tipis: jangan terlalu kecil)
GAUSS_KSIZE = 3             # ukuran kernel Gaussian (ganjil)
GAUSS_SIGMA = 1.0           # sigma Gaussian

# --- Canny: ambang otomatis relatif terhadap median intensitas ---
CANNY_LOW_RATIO = 0.66
CANNY_HIGH_RATIO = 1.33

# --- HOG ---
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16),
                  cells_per_block=(2, 2), block_norm="L2")
FEATURE_MODE = "both"       # default fungsi extract_features; 02_latih_evaluasi.py membandingkan gray/edge/both & memilih terbaik
                            # "gray" = HOG citra blur | "edge" = HOG peta tepi Canny | "both" = gabungan

# --- Data & evaluasi ---
GOOD_PER_SCRATCH = 1.0      # rasio jumlah citra bagus : goresan (1.0 = seimbang)
N_FOLDS = 5
SEED = 42
AUGMENT = True              # rotasi 0/90/180/270 derajat, HANYA pada data latih
CONFIGS = [("linear", 1.0), ("rbf", 1.0), ("rbf", 10.0)]   # (kernel, C) yang dibandingkan

# --- Lokalisasi goresan: SVM tingkat patch (HOG pada jendela geser) ---
PATCH_WIN = 64              # ukuran jendela (piksel, pada citra IMG_SIZE)
PATCH_STRIDE = 16           # langkah geser jendela
PATCH_POS_MIN_PX = 15       # jendela dianggap "goresan" bila memuat >= segini piksel mask ground truth
PATCH_NEG_RATIO = 20        # batas jumlah patch negatif = PATCH_NEG_RATIO x jumlah patch positif
PATCH_HOG = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2")
HEAT_THR = 0.0              # ambang skor heatmap (decision function > HEAT_THR -> daerah goresan)

# --- Segmentasi area goresan ---
ROI_ERODE = 9               # erosi mask objek agar kontur luar tidak ikut terdeteksi (piksel)
CLOSE_K = 3                 # kernel closing morfologi
MIN_COMP_AREA = 20          # komponen lebih kecil dari ini (piksel) dibuang

OUT_DIR = Path("hasil")
