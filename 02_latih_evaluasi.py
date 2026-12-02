"""Langkah 2: latih & evaluasi SVM (HOG dari citra + peta tepi Canny).

Keluaran di folder hasil/: cv_tabel.csv, metrics.json, confusion_matrix.png, segmentasi.csv, model.joblib
Evaluasi memakai stratified K-fold; augmentasi (rotasi) HANYA pada data latih tiap fold -> tidak ada kebocoran data.
"""
import json

import cv2
import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

import config as C
import pipeline as P

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C.OUT_DIR.mkdir(exist_ok=True)
manifest = P.build_manifest()
paths = [p for p, _ in manifest]
y = np.array([lab for _, lab in manifest])
imgs = [P.load_gray(p) for p in paths]
print(f"Data: {len(y)} citra (bagus={np.sum(y == 0)}, goresan={np.sum(y == 1)})")

# fitur untuk rotasi 0/90/180/270 (indeks 0 = tanpa rotasi) -> dihitung sekali, dipakai ulang tiap fold
n_rot = 4 if C.AUGMENT else 1
Fg = np.array([[P.extract_features(np.rot90(im, k).copy(), "gray") for k in range(n_rot)] for im in imgs])
Fe = np.array([[P.extract_features(np.rot90(im, k).copy(), "edge") for k in range(n_rot)] for im in imgs])
FEATS = {"gray": Fg, "edge": Fe, "both": np.concatenate([Fg, Fe], axis=2)}
print("Dimensi fitur per citra: " + ", ".join(f"{k}={v.shape[2]}" for k, v in FEATS.items()))


def cv_eval(F, fitur, kernel, c_val):
    skf = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    pred = np.zeros(len(y), int)
    score = np.zeros(len(y))
    for tr, te in skf.split(np.zeros(len(y)), y):
        Xtr = F[tr].reshape(-1, F.shape[2])                 # semua rotasi dari data latih
        ytr = np.repeat(y[tr], n_rot)
        clf = SVC(kernel=kernel, C=c_val, gamma="scale", class_weight="balanced").fit(Xtr, ytr)
        score[te] = clf.decision_function(F[te, 0])          # data uji: tanpa rotasi
        pred[te] = (score[te] > 0).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(fitur=fitur, kernel=kernel, C=c_val, TP=int(tp), FN=int(fn), FP=int(fp), TN=int(tn),
                akurasi=accuracy_score(y, pred), presisi=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred), F1=f1_score(y, pred), AUC=roc_auc_score(y, score))


# perbandingan model/parameter: jenis fitur (ablasi Canny vs HOG citra) x kernel x C
rows = [cv_eval(FEATS[m], m, k, c) for m in ["gray", "edge", "both"] for k, c in C.CONFIGS]
tabel = pd.DataFrame(rows)
print("\nPerbandingan model/parameter (CV gabungan semua fold):")
print(tabel.round(3).to_string(index=False))
tabel.to_csv(C.OUT_DIR / "cv_tabel.csv", index=False)

best = max(rows, key=lambda r: (r["F1"], r["AUC"]))
F = FEATS[best["fitur"]]
print(f"\nTerbaik: fitur={best['fitur']}, kernel={best['kernel']}, C={best['C']}  (F1={best['F1']:.3f})")
print("Catatan: konfigurasi dipilih dari CV yang sama -> angka sedikit optimistik; laporkan sebagai indikatif.")

json.dump({k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in best.items()},
          open(C.OUT_DIR / "metrics.json", "w"), indent=2)

# confusion matrix
cm = np.array([[best["TN"], best["FP"]], [best["FN"], best["TP"]]])
fig, ax = plt.subplots(figsize=(4, 3.6))
ax.imshow(cm, cmap="Blues")
ax.set_xticks([0, 1], ["Bagus", "Goresan"])
ax.set_yticks([0, 1], ["Bagus", "Goresan"])
ax.set_xlabel("Prediksi")
ax.set_ylabel("Aktual")
ax.set_title(f"Confusion matrix ({best['fitur']}, {best['kernel']}, C={best['C']})", fontsize=9)
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
fig.tight_layout()
fig.savefig(C.OUT_DIR / "confusion_matrix.png", dpi=150)
print("Tersimpan: confusion_matrix.png")

# ---- evaluasi lokalisasi/segmentasi goresan (CV per citra, patch-SVM dilatih hanya dari fold latih) ----
gts = [P.load_gt(p) if lab == 1 else None for p, lab in zip(paths, y)]
if any(g is not None for g in gts):
    print("\nEvaluasi segmentasi area goresan (CV, bandingkan Canny saja vs Canny + patch-SVM)...")
    skf = StratifiedKFold(C.N_FOLDS, shuffle=True, random_state=C.SEED)
    seg = []
    for tr, te in skf.split(np.zeros(len(y)), y):
        pclf = P.train_patch_svm([imgs[i] for i in tr], [gts[i] for i in tr])
        for i in te:
            if gts[i] is None:
                continue
            row = dict(file=paths[i].name, area_gt_pct=P.area_percent(gts[i], P.segment_scratch(imgs[i])[1]))
            for nama, clf_ in [("canny", None), ("patchsvm", pclf)]:
                m, obj, _ = P.segment_scratch(imgs[i], clf_)
                d, j = P.dice_iou(m, gts[i])
                row.update({f"area_{nama}_pct": P.area_percent(m, obj), f"Dice_{nama}": d, f"IoU_{nama}": j})
            seg.append(row)
    sd = pd.DataFrame(seg)
    sd.to_csv(C.OUT_DIR / "segmentasi.csv", index=False)
    print(f"  {len(sd)} citra goresan | Canny saja : Dice={sd.Dice_canny.mean():.3f}  IoU={sd.IoU_canny.mean():.3f}")
    print(f"                       | Canny+SVM  : Dice={sd.Dice_patchsvm.mean():.3f}  IoU={sd.IoU_patchsvm.mean():.3f}")
    print(f"  Area goresan rata-rata: GT={sd.area_gt_pct.mean():.2f}%  Canny={sd.area_canny_pct.mean():.2f}%  "
          f"Canny+SVM={sd.area_patchsvm_pct.mean():.2f}%")
    print("  Catatan: ini 5-fold CV (estimasi generalisasi jujur). Patch-SVM per fold hanya dilatih dari ~18 citra")
    print("  goresan sehingga tidak stabil. Model final yang dipakai dashboard dilatih semua citra -> in-sample;")
    print("  angkanya ada di hasil/segmentasi_final.csv (jalankan 05_evaluasi_lokalisasi.py). Laporkan keduanya.")
    patch_clf = P.train_patch_svm(imgs, gts)     # model patch final (semua data)
else:
    print("\nMask ground truth tidak ditemukan -> lokalisasi memakai Canny saja.")
    patch_clf = None

# ---- model final: klasifikasi (SEMUA data + rotasi) ----
clf = SVC(kernel=best["kernel"], C=best["C"], gamma="scale", class_weight="balanced")
clf.fit(F.reshape(-1, F.shape[2]), np.repeat(y, n_rot))
joblib.dump({"clf": clf, "patch_clf": patch_clf, "feature_mode": best["fitur"],
             "img_size": C.IMG_SIZE, "cfg": best}, C.OUT_DIR / "model.joblib")
print("\nTersimpan: model.joblib (klasifikasi + patch-SVM)")
