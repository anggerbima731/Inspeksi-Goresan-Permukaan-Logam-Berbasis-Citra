"""Langkah 1: cek struktur dataset, hitung jumlah citra, dan tulis hasil/manifest.csv (path, label)."""
import csv

import config as C
import pipeline as P

root = C.DATA_ROOT / C.CATEGORY
print(f"Dataset : {root.resolve()}")
for sub in ["train/good", "test/good", f"test/{C.DEFECT}", f"ground_truth/{C.DEFECT}"]:
    n = len(list((root / sub).glob("*.png")))
    print(f"  {sub:<28}: {n} berkas")

manifest = P.build_manifest()
n0 = sum(1 for _, y in manifest if y == 0)
n1 = len(manifest) - n0
print(f"\nManifest dipakai: bagus={n0}, goresan={n1}, total={len(manifest)}")

# ukuran citra asli (untuk laporan)
import cv2
im = cv2.imread(str(manifest[0][0]))
print(f"Ukuran citra asli: {im.shape[1]}x{im.shape[0]}, kanal={im.shape[2] if im.ndim == 3 else 1}")

C.OUT_DIR.mkdir(exist_ok=True)
with open(C.OUT_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["path", "label"])
    for p, y in manifest:
        w.writerow([p, y])
print("Tersimpan:", C.OUT_DIR / "manifest.csv")
