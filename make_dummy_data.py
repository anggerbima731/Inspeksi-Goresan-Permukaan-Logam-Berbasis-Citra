"""Membuat data SINTETIS (bukan MVTec asli) dengan struktur folder yang sama, hanya untuk menguji bahwa
seluruh kode berjalan sebelum dataset asli selesai diunduh. Hasil akurasinya TIDAK boleh dilaporkan.

Pakai:
    python make_dummy_data.py
    (Windows PowerShell)  $env:MVTEC_ROOT="dummy_mvtec"; python 02_latih_evaluasi.py
    (Linux/Mac)           MVTEC_ROOT=dummy_mvtec python 02_latih_evaluasi.py
"""
from pathlib import Path

import cv2
import numpy as np

ROOT = Path("dummy_mvtec") / "metal_nut"
S = 256
rng = np.random.default_rng(0)


def make_nut(rng):
    img = (40 + rng.normal(0, 3, (S, S))).clip(0, 255).astype(np.uint8)       # latar gelap
    c = (S // 2 + rng.integers(-8, 9), S // 2 + rng.integers(-8, 9))
    cv2.circle(img, c, 95, 170, -1)                                            # badan
    cv2.circle(img, c, 60, 150, 3)                                             # alur
    cv2.circle(img, c, 28, 40, -1)                                             # lubang
    img = img + rng.normal(0, 4, img.shape).astype(np.int16)
    return np.clip(img, 0, 255).astype(np.uint8), c


def add_scratch(img, c, rng):
    mask = np.zeros_like(img)
    ang = rng.uniform(0, 2 * np.pi)
    r0, r1 = rng.uniform(35, 55), rng.uniform(70, 90)
    p0 = (int(c[0] + r0 * np.cos(ang)), int(c[1] + r0 * np.sin(ang)))
    p1 = (int(c[0] + r1 * np.cos(ang + 0.3)), int(c[1] + r1 * np.sin(ang + 0.3)))
    cv2.line(img, p0, p1, 235, 2)
    cv2.line(mask, p0, p1, 255, 2)
    return img, mask


def save(p, im):
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), im)


for i in range(60):
    save(ROOT / "train" / "good" / f"{i:03d}.png", make_nut(rng)[0])
for i in range(12):
    save(ROOT / "test" / "good" / f"{i:03d}.png", make_nut(rng)[0])
for i in range(23):
    im, c = make_nut(rng)
    im, m = add_scratch(im, c, rng)
    save(ROOT / "test" / "scratch" / f"{i:03d}.png", im)
    save(ROOT / "ground_truth" / "scratch" / f"{i:03d}_mask.png", m)
print("Data sintetis dibuat di", ROOT.resolve())
