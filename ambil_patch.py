"""Ambil patch 3x3 nyata di TEPI goresan -> cetak baris siap tempel untuk 03_hitung_tangan.py.

Pakai:  python ambil_patch.py        (citra goresan pertama)
        python ambil_patch.py 5      (citra goresan ke-6; angka = indeks mulai 0)
"""
import sys

import cv2
import numpy as np

import config as C
import pipeline as P

files = sorted((C.DATA_ROOT / C.CATEGORY / "test" / C.DEFECT).glob("*.png"))
idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
p = files[idx]
im, gt = P.load_gray(p), P.load_gt(p)
if gt is None:
    raise SystemExit(f"Mask ground truth tidak ditemukan untuk {p.name}")

# cari titik di sekitar goresan dengan gradien paling kuat -> hitungan Sobel/Canny jadi menarik
_, _, mag, _ = P.sobel(P.gaussian(P.normalize(im)))
near = cv2.dilate(gt, np.ones((5, 5), np.uint8)) > 0
mag = np.where(near, mag, 0)
y, x = np.unravel_index(int(np.argmax(mag)), mag.shape)
y = min(max(int(y), 1), im.shape[0] - 2)
x = min(max(int(x), 1), im.shape[1] - 2)
patch = im[y - 1:y + 2, x - 1:x + 2]

print(f"Citra: {p.name}  | pusat patch (baris={y}, kolom={x})")
print("Salin SATU baris di bawah ini, lalu tempel menggantikan definisi PATCH di 03_hitung_tangan.py:\n")
print(f"PATCH = np.array({patch.tolist()}, dtype=np.float32)")
