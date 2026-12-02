"""Langkah 4: gambar panel tahapan pipeline (untuk slide/video).

Pakai:  python 04_visual_pipeline.py                 -> memakai citra goresan pertama di dataset
        python 04_visual_pipeline.py path\\ke\\citra.png
Hasil: hasil/pipeline_<nama>.png
"""
import sys
from pathlib import Path

import cv2
import joblib
import matplotlib
import numpy as np
from skimage.feature import hog

import config as C
import pipeline as P

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C.OUT_DIR.mkdir(exist_ok=True)
if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    path = sorted((C.DATA_ROOT / C.CATEGORY / "test" / C.DEFECT).glob("*.png"))[0]
img = P.load_gray(path)

model_path = C.OUT_DIR / "model.joblib"
patch_clf = joblib.load(model_path).get("patch_clf") if model_path.exists() else None

f = P.normalize(img)
b = P.gaussian(f)
_, _, mag, _ = P.sobel(b)
edge, (lo, hi) = P.canny(b)
_, hog_img = hog(b, visualize=True, feature_vector=True, **C.HOG_PARAMS)
mask, obj, hm = P.segment_scratch(img, patch_clf)
gt = P.load_gt(path)

panels = [("1. Citra grayscale (resize)", img, "gray"),
          ("2. Normalisasi min-max", f, "gray"),
          ("3. Gaussian (sigma=%.1f)" % C.GAUSS_SIGMA, b, "gray"),
          ("4. Magnitudo Sobel |G|", mag, "magma"),
          (f"5. Canny (T={lo},{hi})", edge, "gray"),
          ("6. Visualisasi HOG", hog_img, "gray")]
if hm is not None:
    panels.append(("7. Heatmap skor patch-SVM", hm, "jet"))
panels.append(("8. Mask goresan (prediksi)", P.overlay(img, mask), None))
if gt is not None:
    panels.append(("Ground truth", P.overlay(img, gt, (0, 255, 0)), None))

cols = 3
rows = int(np.ceil(len(panels) / cols))
fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
for ax in np.atleast_1d(axs).ravel():
    ax.axis("off")
for ax, (t, im, cm) in zip(np.atleast_1d(axs).ravel(), panels):
    ax.imshow(im, cmap=cm)
    ax.set_title(t, fontsize=11)
fig.suptitle(f"{path.name}  |  area goresan prediksi = {P.area_percent(mask, obj):.2f}% dari objek", fontsize=12)
fig.tight_layout()
out = C.OUT_DIR / f"pipeline_{path.stem}.png"
fig.savefig(out, dpi=130)
print("Tersimpan:", out)
