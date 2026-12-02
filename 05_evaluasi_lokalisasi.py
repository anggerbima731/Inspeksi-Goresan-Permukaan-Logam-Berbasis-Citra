"""Langkah 5: evaluasi lokalisasi goresan oleh model yang DIPAKAI DASHBOARD (model.joblib).

Kenapa ada berkas ini?
- `02_latih_evaluasi.py` mengevaluasi lokalisasi lewat 5-fold CV: patch-SVM dilatih HANYA dari fold latih
  (sekitar 18 citra goresan) lalu diuji pada fold uji. Ini estimasi generalisasi yang JUJUR, tetapi data latih
  goresan terlalu sedikit sehingga patch-SVM menjadi tidak stabil dan banyak mask kosong.
- `model.joblib` (yang dipakai dashboard) dilatih pada SEMUA citra goresan. Jadi angka di sini adalah IN-SAMPLE
  (optimistis): model sudah "melihat" citra yang diuji. Ini yang membuat demo dashboard terlihat bagus.

Keduanya dilaporkan terpisah supaya jujur. Jangan mengklaim angka in-sample sebagai akurasi generalisasi.

Keluaran: hasil/segmentasi_final.csv
Pakai:    python 05_evaluasi_lokalisasi.py
"""
import joblib
import numpy as np
import pandas as pd

import config as C
import pipeline as P

C.OUT_DIR.mkdir(exist_ok=True)
bundle = joblib.load(C.OUT_DIR / "model.joblib")
patch_clf = bundle.get("patch_clf")

paths = sorted((C.DATA_ROOT / C.CATEGORY / "test" / C.DEFECT).glob("*.png"))
if not paths:
    raise SystemExit(f"Citra goresan tidak ditemukan di {C.DATA_ROOT / C.CATEGORY / 'test' / C.DEFECT}")

print(f"Mengevaluasi {len(paths)} citra goresan dengan model final (in-sample, HEAT_THR={C.HEAT_THR}).")
print("Menghitung heatmap patch-SVM per citra (bisa beberapa menit)...\n")

rows = []
for i, p in enumerate(paths, 1):
    im, gt = P.load_gray(p), P.load_gt(p)
    if gt is None:
        continue
    m_svm, obj, _ = P.segment_scratch(im, patch_clf)   # seperti dashboard
    m_can, _, _ = P.segment_scratch(im, None)           # Canny saja (tanpa patch-SVM)
    d_svm, j_svm = P.dice_iou(m_svm, gt)
    d_can, j_can = P.dice_iou(m_can, gt)
    rows.append(dict(
        file=p.name,
        area_gt_pct=P.area_percent(gt, obj),
        area_canny_pct=P.area_percent(m_can, obj), Dice_canny=d_can, IoU_canny=j_can,
        area_patchsvm_pct=P.area_percent(m_svm, obj), Dice_patchsvm=d_svm, IoU_patchsvm=j_svm,
    ))
    print(f"  {i:2d}/{len(paths)} {p.name}", flush=True)

sd = pd.DataFrame(rows)
sd.to_csv(C.OUT_DIR / "segmentasi_final.csv", index=False)

print("\n=== Lokalisasi: model final (IN-SAMPLE, dipakai dashboard) ===")
print(f"  {len(sd)} citra | Canny saja : Dice={sd.Dice_canny.mean():.3f}  IoU={sd.IoU_canny.mean():.3f}  "
      f"area={sd.area_canny_pct.mean():.2f}%")
print(f"            | Canny+SVM  : Dice={sd.Dice_patchsvm.mean():.3f}  IoU={sd.IoU_patchsvm.mean():.3f}  "
      f"area={sd.area_patchsvm_pct.mean():.2f}%  (kosong={int((sd.area_patchsvm_pct == 0).sum())}/{len(sd)})")
print(f"  Area ground truth rata-rata = {sd.area_gt_pct.mean():.2f}% dari objek")
print("Tersimpan:", C.OUT_DIR / "segmentasi_final.csv")

cv_path = C.OUT_DIR / "segmentasi.csv"
if cv_path.exists():
    cv = pd.read_csv(cv_path)
    print("\n=== Pembanding: lokalisasi 5-fold CV dari 02 (estimasi GENERALISASI yang jujur) ===")
    print(f"  {len(cv)} citra | Canny saja : Dice={cv.Dice_canny.mean():.3f}  IoU={cv.IoU_canny.mean():.3f}")
    print(f"            | Canny+SVM  : Dice={cv.Dice_patchsvm.mean():.3f}  IoU={cv.IoU_patchsvm.mean():.3f}  "
          f"(kosong={int((cv.area_patchsvm_pct == 0).sum())}/{len(cv)})")
    print("\nCatatan tafsir:")
    print("  - Angka CV rendah karena patch-SVM per fold hanya belajar dari ~18 citra goresan.")
    print("  - Angka model final tinggi karena in-sample (semua citra ikut dilatih).")
    print("  - Tulis keduanya apa adanya di laporan/video; jangan klaim angka in-sample sebagai generalisasi.")
