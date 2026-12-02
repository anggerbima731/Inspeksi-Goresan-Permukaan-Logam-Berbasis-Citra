"""Langkah 3: BAHAN HITUNGAN MATEMATIKA untuk video.

Setiap bagian mencetak langkah hitung (yang kamu tulis tangan di video) lalu membandingkannya dengan hasil
OpenCV / scikit-image / scikit-learn. Cocok = bukti hitunganmu benar. Angka patch di bawah boleh kamu ganti
dengan patch dari citra goresanmu sendiri (lihat PANDUAN.md, bagian 'Ambil patch nyata').
"""
import json

import cv2
import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC

import config as C

np.set_printoptions(precision=4, suppress=True)


def judul(t):
    print("\n" + "=" * 72 + f"\n{t}\n" + "=" * 72)


# Patch 3x3 contoh (nilai keabuan 0-255). GANTI dengan patch dari citra goresanmu bila mau.
PATCH = np.array([[52, 60, 80],
                  [50, 58, 90],
                  [49, 57, 100]], dtype=np.float32)

# ------------------------------------------------------------------ 1
judul("1. GRAYSCALE, NORMALISASI MIN-MAX, RESIZE (AREA-AVERAGING DAN BILINEAR)")
R, G, B = 200, 120, 40
print(f"Grayscale   : Y = 0.299R + 0.587G + 0.114B = 0.299*{R} + 0.587*{G} + 0.114*{B} = "
      f"{0.299 * R + 0.587 * G + 0.114 * B:.3f}")
fmin, fmax = PATCH.min(), PATCH.max()
print(f"Min-max     : f' = (f - {fmin:.0f}) / ({fmax:.0f} - {fmin:.0f})")
print((PATCH - fmin) / (fmax - fmin))
blok = PATCH[:2, :2]
print(f"Resize saat MENGECIL (area-averaging), contoh 2x2 -> 1 piksel: ({blok[0,0]:.0f}+{blok[0,1]:.0f}+"
      f"{blok[1,0]:.0f}+{blok[1,1]:.0f})/4 = {blok.mean():.2f}   | OpenCV INTER_AREA: "
      f"{cv2.resize(blok, (1, 1), interpolation=cv2.INTER_AREA)[0, 0]:.2f}")
print("(Bilinear di bawah dipakai saat MEMPERBESAR.)")
a, b = 0.4, 0.7
f00, f10, f01, f11 = PATCH[0, 0], PATCH[0, 1], PATCH[1, 0], PATCH[1, 1]
terms = [(1 - a) * (1 - b) * f00, a * (1 - b) * f10, (1 - a) * b * f01, a * b * f11]
print(f"Bilinear di (a={a}, b={b}) dari 4 piksel {f00:.0f},{f10:.0f},{f01:.0f},{f11:.0f}:")
print("  f = (1-a)(1-b)f00 + a(1-b)f10 + (1-a)b f01 + ab f11")
print("    = " + " + ".join(f"{t:.2f}" for t in terms) + f" = {sum(terms):.2f}")

# ------------------------------------------------------------------ 2
judul("2. FILTER GAUSSIAN (KONVOLUSI) 3x3, sigma = 1")
sig = C.GAUSS_SIGMA
xs = np.array([-1, 0, 1])
raw = np.exp(-(xs[None, :] ** 2 + xs[:, None] ** 2) / (2 * sig ** 2))
print("Bobot mentah e^{-(x^2+y^2)/(2 sigma^2)} (faktor 1/(2 pi sigma^2) hilang saat normalisasi):")
print(raw)
print(f"Jumlah = {raw.sum():.4f}  -> kernel ternormalisasi = bobot / jumlah:")
kern = raw / raw.sum()
print(kern, f"(jumlah = {kern.sum():.4f})")
manual = float((kern * PATCH).sum())
cvres = cv2.GaussianBlur(PATCH, (3, 3), sig, borderType=cv2.BORDER_REFLECT_101)[1, 1]
print(f"Piksel tengah setelah konvolusi = sum(w*f) = {manual:.4f}   | OpenCV: {cvres:.4f}")

# ------------------------------------------------------------------ 3
judul("3. GRADIEN SOBEL DAN CANNY")
kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
ky = kx.T
gx, gy = float((kx * PATCH).sum()), float((ky * PATCH).sum())
mag, ang = np.hypot(gx, gy), np.degrees(np.arctan2(gy, gx))
print("Gx = sum(Kx * patch) ; Kx = [[-1,0,1],[-2,0,2],[-1,0,1]]")
print(f"Gx = {gx:.0f}  | Gy = {gy:.0f}")
print(f"|G| = sqrt(Gx^2 + Gy^2) = sqrt({gx ** 2:.0f} + {gy ** 2:.0f}) = {mag:.4f}")
print(f"theta = arctan(Gy/Gx) = arctan({gy:.0f}/{gx:.0f}) = {ang:.4f} derajat")
print(f"OpenCV Sobel: Gx={cv2.Sobel(PATCH, cv2.CV_32F, 1, 0, ksize=3)[1, 1]:.0f}, "
      f"Gy={cv2.Sobel(PATCH, cv2.CV_32F, 0, 1, ksize=3)[1, 1]:.0f}")
q = int(np.round(((ang % 180) / 45))) % 4 * 45
print(f"Canny - non-maximum suppression: arah gradien dikuantisasi ke {q} derajat; piksel dipertahankan hanya "
      f"jika |G|-nya lebih besar dari 2 tetangga searah gradien.")
med = 100
lo, hi = int(C.CANNY_LOW_RATIO * med), int(C.CANNY_HIGH_RATIO * med)
print(f"Canny - ambang otomatis: median intensitas = {med} -> T_low = {C.CANNY_LOW_RATIO}*{med} = {lo}, "
      f"T_high = {C.CANNY_HIGH_RATIO}*{med} = {hi}")
for m in [mag, 100.0, 40.0]:
    st = "TEPI KUAT" if m >= hi else ("kandidat (dipertahankan jika bersambung ke tepi kuat)" if m >= lo else "dibuang")
    print(f"  |G| = {m:6.1f} -> {st}")

# ------------------------------------------------------------------ 4
judul("4. HOG (HISTOGRAM OF ORIENTED GRADIENTS)")
rng = np.random.default_rng(1)
cell = (rng.integers(40, 200, (8, 8))).astype(np.float32) / 255.0
print("Sel contoh 8x8 (program utama memakai sel %dx%d; langkahnya identik)." % C.HOG_PARAMS["pixels_per_cell"])
gyc, gxc = np.zeros_like(cell), np.zeros_like(cell)
gyc[1:-1, :] = cell[2:, :] - cell[:-2, :]      # turunan [-1, 0, 1] (dipakai skimage)
gxc[:, 1:-1] = cell[:, 2:] - cell[:, :-2]
magc = np.hypot(gxc, gyc)
angc = np.degrees(np.arctan2(gyc, gxc)) % 180   # tak bertanda: 0-180
binc = np.minimum((angc // 20).astype(int), 8)  # lebar bin 180/9 = 20 derajat
print("Tiga piksel pertama: gx = f(x+1)-f(x-1), gy = f(y+1)-f(y-1), |g|, sudut, bin")
for (i, j) in [(1, 1), (1, 2), (2, 1)]:
    print(f"  piksel({i},{j}): gx={gxc[i, j]:+.4f} gy={gyc[i, j]:+.4f} |g|={magc[i, j]:.4f} "
          f"sudut={angc[i, j]:6.2f} -> bin {binc[i, j]} (rentang {binc[i, j] * 20}-{binc[i, j] * 20 + 20})")
hist = np.array([magc[binc == k].sum() for k in range(9)])
print("Histogram sel (jumlah |g| per bin):", hist)
norm = np.sqrt((hist ** 2).sum() + 1e-5 ** 2)
print(f"Normalisasi L2: v' = v / sqrt(sum(v^2) + eps^2) ; sqrt(sum v^2) = {norm:.4f}")
print("v' =", hist / norm)
ref = hog(cell, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(1, 1), block_norm="L2",
          feature_vector=True)
print("skimage   :", ref, f"| selisih maks = {np.abs(hist / norm - ref).max():.2e}")
print("(Catatan: skimage memakai voting 'hard' ke satu bin; makalah HOG asli membagi proporsional ke 2 bin.)")
s, (cx, cy), (bx, by) = C.IMG_SIZE, C.HOG_PARAMS["pixels_per_cell"], C.HOG_PARAMS["cells_per_block"]
ncx, ncy = s // cx, s // cy
nbx, nby = ncx - bx + 1, ncy - by + 1
dim = nbx * nby * bx * by * C.HOG_PARAMS["orientations"]
real = len(hog(np.zeros((s, s)), feature_vector=True, **C.HOG_PARAMS))
print(f"Dimensi fitur: citra {s}x{s}, sel {cx}x{cy} -> {ncx}x{ncy} sel; blok {bx}x{by} geser 1 sel -> "
      f"{nbx}x{nby} = {nbx * nby} blok;")
print(f"   {nbx * nby} blok x ({bx}x{by} sel x {C.HOG_PARAMS['orientations']} bin) = {dim} fitur  | skimage: {real}")
print(f"   Mode '{C.FEATURE_MODE}' menggabungkan HOG citra + HOG peta Canny -> {real * (2 if C.FEATURE_MODE == 'both' else 1)} fitur total.")

# ------------------------------------------------------------------ 5
judul("5. SVM (MARGIN MAKSIMAL)")
X = np.array([[1, 1], [3, 3], [0, 1], [4, 4]], float)
yy = np.array([-1, 1, -1, 1])
clf = SVC(kernel="linear", C=1e6).fit(X, yy)
w, b0 = clf.coef_[0], clf.intercept_[0]
print("Data 2D: (1,1)->-1, (0,1)->-1, (3,3)->+1, (4,4)->+1. Support vector: (1,1) dan (3,3).")
print("Syarat di support vector: y(w.x + b) = 1.  Dengan w = (a, a):")
print("   (1,1): 2a + b = -1 ;  (3,3): 6a + b = +1  -> 4a = 2 -> a = 0.5 ; b = -1 - 2(0.5) = -2")
print(f"sklearn   : w = {w}, b = {b0:.4f}, support vectors = {clf.support_vectors_.tolist()}")
print(f"Margin = 2/||w|| = 2/{np.linalg.norm(w):.4f} = {2 / np.linalg.norm(w):.4f}  (= jarak antar support vector 2*sqrt(2))")
ay = np.round(clf.dual_coef_[0], 4)
print(f"Bentuk dual: w = sum(alpha_i y_i x_i) ; alpha*y dari sklearn = {ay} -> "
      f"w = {ay[0]}*(1,1) + {ay[1]}*(3,3) = {np.round(ay @ clf.support_vectors_, 4)}")
xt = np.array([4, 2])
print(f"Uji x=(4,2): f(x) = w.x + b = 0.5*4 + 0.5*2 - 2 = {w @ xt + b0:.2f} -> kelas {'+1' if w @ xt + b0 > 0 else '-1'}")
gam = 0.5
d2 = float(((X[0] - X[1]) ** 2).sum())
print(f"Kernel RBF: K(x,x') = exp(-gamma ||x-x'||^2); gamma={gam}, ||(1,1)-(3,3)||^2 = {d2:.0f} -> K = e^(-{gam * d2:.0f}) = {np.exp(-gam * d2):.4f}")
print("Soft margin (data nyata): min 1/2||w||^2 + C*sum(xi) ; syarat y(w.x+b) >= 1 - xi, xi >= 0.")

# ------------------------------------------------------------------ 6
judul("6. METRIK EVALUASI")
try:
    m = json.load(open(C.OUT_DIR / "metrics.json"))
    TP, FN, FP, TN = m["TP"], m["FN"], m["FP"], m["TN"]
    print("(memakai hasil nyata dari hasil/metrics.json)")
except FileNotFoundError:
    TP, FN, FP, TN = 20, 3, 2, 20
    print("(angka CONTOH; jalankan 02_latih_evaluasi.py untuk memakai hasil nyatamu)")
n = TP + FN + FP + TN
acc, pre, rec = (TP + TN) / n, TP / max(1, TP + FP), TP / max(1, TP + FN)
f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
print(f"Confusion matrix: TP={TP} FN={FN} FP={FP} TN={TN}  (n={n})")
print(f"Akurasi = (TP+TN)/n = ({TP}+{TN})/{n} = {acc:.4f}")
print(f"Presisi = TP/(TP+FP) = {TP}/({TP}+{FP}) = {pre:.4f}")
print(f"Recall  = TP/(TP+FN) = {TP}/({TP}+{FN}) = {rec:.4f}")
print(f"F1      = 2PR/(P+R) = 2*{pre:.4f}*{rec:.4f}/({pre:.4f}+{rec:.4f}) = {f1:.4f}")

# ------------------------------------------------------------------ 7
judul("7. AREA GORESAN, DICE, IoU")
gt = np.zeros((5, 5), int)
gt[1, 0:4] = 1
gt[2, 1:5] = 1
pr = np.zeros((5, 5), int)
pr[1, 1:4] = 1
pr[2, 1:3] = 1
pr[3, 2] = 1
print("Mask ground truth G:\n", gt, "\nMask prediksi P:\n", pr)
inter = int((gt & pr).sum())
nG, nP = int(gt.sum()), int(pr.sum())
print(f"|G|={nG}, |P|={nP}, |P irisan G|={inter}, |P gabungan G|={nG + nP - inter}")
print(f"Dice = 2|P^G|/(|P|+|G|) = 2*{inter}/({nP}+{nG}) = {2 * inter / (nP + nG):.4f}")
print(f"IoU  = |P^G|/|P u G|   = {inter}/{nG + nP - inter} = {inter / (nG + nP - inter):.4f}")
print(f"Persen area goresan = piksel goresan / piksel objek x 100. Contoh: {nP} / 1200 x 100 = {100 * nP / 1200:.2f} %")
print("(Satuan piksel/persen: MVTec tidak memberi skala mm, jadi jangan menyebut mm^2.)")

# ------------------------------------------------------------------ 8
judul("8. SAMPLING/ADC DAN DFT  (konsep tambahan dari daftar 'materi yang sah' di rubrik)")
print("-- a. Kuantisasi ADC pada sensor kamera --")
Nbit, Vfs = 8, 1.0
delta = Vfs / 2 ** Nbit
print(f"Citra {Nbit}-bit: 2^{Nbit} = {2 ** Nbit} level. Langkah kuantisasi Delta = Vfs/2^N = {Vfs}/{2 ** Nbit} = {delta * 1000:.3f} mV")
print(f"Galat kuantisasi maksimum = Delta/2 = {delta / 2 * 1000:.3f} mV")
print(f"SNR kuantisasi (sinyal skala penuh, perkiraan) = 6.02N + 1.76 = 6.02*{Nbit} + 1.76 = {6.02 * Nbit + 1.76:.2f} dB")

print("\n-- b. Sampling spasial dan teorema Nyquist saat resize --")
asli = 700      # ukuran citra MVTec metal_nut (700x700) - cek dengan 01_siapkan_data.py
skala = C.IMG_SIZE / asli
print(f"Resize {asli} -> {C.IMG_SIZE} px = sampling ulang dengan faktor s = {C.IMG_SIZE}/{asli} = {skala:.4f}")
print(f"Nyquist: butuh >= 2 sampel melintang goresan -> lebar_asli x s >= 2 -> lebar_asli >= 2/s = {2 / skala:.2f} px")
for w in (3, 6):
    print(f"  goresan selebar {w} px -> {w * skala:.2f} px setelah resize  -> "
          f"{'AMAN (>= 2 px)' if w * skala >= 2 else 'RISIKO hilang/aliasing (< 2 px)'}")
print("Karena itu resize memakai area-averaging (low-pass) dan IMG_SIZE tidak dibuat terlalu kecil.")

print("\n-- c. DFT 4 titik pada profil garis yang memotong goresan --")
xg = np.array([60.0, 60.0, 200.0, 60.0])     # 3 piksel latar + 1 piksel goresan terang
N = len(xg)
print("x[n] =", xg, " ; X[k] = sum_n x[n] e^{-j 2 pi k n / N}")
X0 = xg.sum()
X1 = (xg[0] - xg[2]) + 1j * (xg[3] - xg[1])
X2 = xg[0] - xg[1] + xg[2] - xg[3]
X3 = np.conj(X1) + 0j      # +0j membuang tanda "-0" pada bagian imajiner
Xm = np.array([X0, X1, X2, X3])
print(f"X[0] = {xg[0]:.0f}+{xg[1]:.0f}+{xg[2]:.0f}+{xg[3]:.0f} = {X0:.0f}")
print(f"X[1] = (x0-x2) + j(x3-x1) = ({xg[0]:.0f}-{xg[2]:.0f}) + j({xg[3]:.0f}-{xg[1]:.0f}) = {X1.real:.0f} + {X1.imag:.0f}j")
print(f"X[2] = x0-x1+x2-x3 = {X2:.0f} ; X[3] = konjugat X[1] = {X3.real:.0f} + {X3.imag:.0f}j")
Xf = np.fft.fft(xg)
print("np.fft.fft:", np.round(Xf, 4), "| selisih maks =", f"{np.abs(Xm - Xf).max():.1e}")
print("Magnitudo |X[k]| =", np.abs(Xm), "-> goresan (lonjakan sempit) memiliki energi di SEMUA frekuensi, termasuk tinggi.")
print(f"Parseval: sum|x|^2 = {np.sum(xg ** 2):.0f}  ;  (1/N) sum|X|^2 = {np.sum(np.abs(Xm) ** 2) / N:.0f}")

print("\n-- d. Teorema konvolusi: filter Gaussian = pelemahan frekuensi tinggi --")
k1 = cv2.getGaussianKernel(3, C.GAUSS_SIGMA)[:, 0]
print(f"Kernel Gaussian 1D 3 titik (sigma={C.GAUSS_SIGMA}): {np.round(k1, 4)}")
print("Respons frekuensi H(f) = k_tengah + 2*k_samping*cos(2*pi*f)   (f dalam siklus/piksel, 0 sampai 0.5)")
for f_ in (0.0, 0.25, 0.5):
    H = k1[1] + 2 * k1[0] * np.cos(2 * np.pi * f_)
    Href = np.abs(np.fft.fft(k1, 64))[int(f_ * 64)]
    print(f"  f = {f_:4.2f} : H = {k1[1]:.4f} + 2*{k1[0]:.4f}*cos(2*pi*{f_}) = {H:+.4f}  (|H| FFT = {Href:.4f})")
print("Frekuensi tinggi dilemahkan -> goresan tipis ikut melemah, maka sigma dijaga kecil (1.0).")
