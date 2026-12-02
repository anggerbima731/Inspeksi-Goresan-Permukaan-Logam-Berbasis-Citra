"""Fungsi-fungsi pipeline. Setiap fungsi = satu tahap yang punya hitungan matematikanya di 03_hitung_tangan.py."""
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps
from skimage.feature import hog
from sklearn.svm import SVC

import config as C


# ---------- 1. Muat, resize, normalisasi ----------
def to_gray_resized(arr, size=C.IMG_SIZE):
    """arr: citra BGR/gray (uint8). Grayscale Y = 0.299R + 0.587G + 0.114B, lalu resize (area-averaging saat mengecil)."""
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    # Mengecilkan: INTER_AREA (rata-rata area = low-pass, mencegah aliasing/goresan tipis hilang).
    # Memperbesar: INTER_LINEAR (bilinear).
    interp = cv2.INTER_AREA if size < arr.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(arr, (size, size), interpolation=interp)


def load_gray(path, size=C.IMG_SIZE):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Tidak bisa membaca citra: {path}")
    return to_gray_resized(img, size)


def load_gray_bytes(data: bytes, size=C.IMG_SIZE):
    """Baca citra dari byte unggahan/kamera.

    Decode memakai IMREAD_GRAYSCALE agar identik dengan jalur latih (cv2.imread GRAYSCALE).
    Bila foto HP punya EXIF orientation, citra diputar dulu lalu di-encode ulang lossless (PNG).
    """
    try:
        pil = Image.open(BytesIO(data))
        if pil.getexif().get(0x0112, 1) not in (None, 1):
            buf = BytesIO()
            ImageOps.exif_transpose(pil).convert("RGB").save(buf, format="PNG")
            data = buf.getvalue()
    except Exception:
        pass
    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise ValueError("File bukan citra yang valid")
    return to_gray_resized(arr, size)


def normalize(img_u8):
    """Min-max: f' = (f - fmin) / (fmax - fmin)  -> [0, 1]."""
    f = img_u8.astype(np.float32)
    rng = float(f.max() - f.min())
    return (f - f.min()) / rng if rng > 0 else np.zeros_like(f)


# ---------- 2. Filtering Gaussian ----------
def gaussian(img01):
    return cv2.GaussianBlur(img01, (C.GAUSS_KSIZE, C.GAUSS_KSIZE), C.GAUSS_SIGMA)


# ---------- 3. Gradien Sobel & Canny ----------
def sobel(img01):
    gx = cv2.Sobel(img01, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img01, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx))
    return gx, gy, mag, ang


def canny(img01):
    """Canny dengan ambang otomatis: low = 0.66*median, high = 1.33*median (skala 0-255)."""
    u8 = (np.clip(img01, 0, 1) * 255).astype(np.uint8)
    med = float(np.median(u8))
    lo = int(max(0, C.CANNY_LOW_RATIO * med))
    hi = int(min(255, C.CANNY_HIGH_RATIO * med))
    hi = max(hi, lo + 1)
    return cv2.Canny(u8, lo, hi), (lo, hi)


# ---------- 4. HOG ----------
def hog_vec(img01):
    return hog(img01.astype(np.float32), feature_vector=True, **C.HOG_PARAMS)


def extract_features(img_u8, mode=None):
    mode = mode or C.FEATURE_MODE
    b = gaussian(normalize(img_u8))
    parts = []
    if mode in ("gray", "both"):
        parts.append(hog_vec(b))
    if mode in ("edge", "both"):
        e, _ = canny(b)
        parts.append(hog_vec(e.astype(np.float32) / 255.0))
    return np.concatenate(parts)


# ---------- 5. Lokalisasi goresan: HOG + SVM pada jendela geser (patch) ----------
def window_coords(size=C.IMG_SIZE):
    w, st = C.PATCH_WIN, C.PATCH_STRIDE
    return [(y, x) for y in range(0, size - w + 1, st) for x in range(0, size - w + 1, st)]


def patch_features(img_u8, coords):
    """HOG(citra blur) + HOG(tepi Canny) untuk tiap jendela."""
    b = gaussian(normalize(img_u8))
    e, _ = canny(b)
    e = e.astype(np.float32) / 255.0
    w = C.PATCH_WIN
    out = []
    for y, x in coords:
        out.append(np.concatenate([hog(b[y:y + w, x:x + w], feature_vector=True, **C.PATCH_HOG),
                                   hog(e[y:y + w, x:x + w], feature_vector=True, **C.PATCH_HOG)]))
    return np.array(out)


def patch_dataset(img_u8, gt01, rng):
    """Label patch: 1 = memuat >= PATCH_POS_MIN_PX piksel goresan, 0 = tidak ada goresan, sisanya diabaikan.
    gt01=None untuk citra bagus. Hanya jendela yang cukup banyak menutupi objek yang dipakai."""
    obj = object_mask(gaussian(normalize(img_u8)))
    w = C.PATCH_WIN
    keep, labels = [], []
    for y, x in window_coords(img_u8.shape[0]):
        if (obj[y:y + w, x:x + w] > 0).mean() < 0.3:
            continue
        npx = 0 if gt01 is None else int((gt01[y:y + w, x:x + w] > 0).sum())
        if npx >= C.PATCH_POS_MIN_PX:
            keep.append((y, x)); labels.append(1)
        elif npx == 0:
            keep.append((y, x)); labels.append(0)
    return keep, np.array(labels, int)


def train_patch_svm(imgs, gts, seed=C.SEED):
    """imgs: list citra uint8; gts: list mask {0/255} atau None (citra bagus)."""
    rng = np.random.default_rng(seed)
    X, Y = [], []
    for im, gt in zip(imgs, gts):
        coords, lab = patch_dataset(im, gt, rng)
        if len(coords):
            X.append(patch_features(im, coords)); Y.append(lab)
    X, Y = np.vstack(X), np.concatenate(Y)
    pos, neg = np.where(Y == 1)[0], np.where(Y == 0)[0]
    max_neg = C.PATCH_NEG_RATIO * max(1, len(pos))
    if len(neg) > max_neg:
        neg = rng.choice(neg, max_neg, replace=False)
    idx = np.concatenate([pos, neg])
    return SVC(kernel="rbf", C=10.0, gamma="scale", class_weight="balanced").fit(X[idx], Y[idx])


def scratch_heatmap(img_u8, patch_clf):
    """Skor SVM tiap jendela, dirata-rata pada piksel yang ditutupi beberapa jendela -> peta skor."""
    size, w = img_u8.shape[0], C.PATCH_WIN
    coords = window_coords(size)
    s = patch_clf.decision_function(patch_features(img_u8, coords))
    acc, cnt = np.zeros((size, size), np.float32), np.zeros((size, size), np.float32)
    for (y, x), v in zip(coords, s):
        acc[y:y + w, x:x + w] += v
        cnt[y:y + w, x:x + w] += 1
    return acc / np.maximum(cnt, 1)


# ---------- 6. Segmentasi area goresan ----------
def object_mask(blur01):
    """Otsu -> pilih polaritas (latar = yang menyentuh tepi) -> komponen terbesar = objek."""
    u8 = (np.clip(blur01, 0, 1) * 255).astype(np.uint8)
    _, m = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    border = np.concatenate([m[0, :], m[-1, :], m[:, 0], m[:, -1]])
    if np.mean(border > 0) > 0.5:       # latar putih -> balik
        m = cv2.bitwise_not(m)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros_like(m)
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return ((lab == k) * 255).astype(np.uint8)


def mask_from_components(obj, edge, hm=None, heat_thr=None):
    """Bentuk mask goresan dari objek + tepi Canny (+ heatmap opsional) pada ambang tertentu.
    Dipisah dari segment_scratch agar dashboard bisa menggeser ambang heatmap tanpa menghitung ulang."""
    thr = C.HEAT_THR if heat_thr is None else heat_thr
    k = max(1, C.ROI_ERODE)
    roi = cv2.erode(obj, np.ones((k, k), np.uint8))
    e = cv2.bitwise_and(edge, roi)
    if hm is not None:
        e = cv2.bitwise_and(e, ((hm > thr) * 255).astype(np.uint8))
    ck = max(1, C.CLOSE_K)
    m = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((ck, ck), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= C.MIN_COMP_AREA:
            out[lab == i] = 255
    return out


def segment_scratch(img_u8, patch_clf=None, heat_thr=None):
    """Tepi Canny di dalam ROI objek -> (jika ada patch_clf: hanya di jendela berskor > heat_thr)
    -> closing -> buang komponen kecil. Return (mask_goresan, mask_objek, heatmap atau None)."""
    b = gaussian(normalize(img_u8))
    obj = object_mask(b)
    edge, _ = canny(b)
    hm = scratch_heatmap(img_u8, patch_clf) if patch_clf is not None else None
    return mask_from_components(obj, edge, hm, heat_thr), obj, hm


def area_percent(scratch_mask, obj_mask):
    """Persen area goresan = piksel goresan / piksel objek x 100 (satuan piksel, bukan mm^2)."""
    return 100.0 * np.count_nonzero(scratch_mask) / max(1, np.count_nonzero(obj_mask))


def dice_iou(pred, gt):
    p, g = pred > 0, gt > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    dice = 2 * inter / max(1, p.sum() + g.sum())
    iou = inter / max(1, union)
    return float(dice), float(iou)


def overlay(img_u8, mask, color=(255, 0, 0)):
    """Tumpuk mask pada citra (RGB) untuk visualisasi."""
    rgb = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    rgb[mask > 0] = (0.4 * rgb[mask > 0] + 0.6 * np.array(color)).astype(np.uint8)
    return rgb


# ---------- 6. Data ----------
def build_manifest(seed=C.SEED):
    """Daftar (path, label): 0 = bagus, 1 = goresan. Kelas bagus disubsampel sesuai GOOD_PER_SCRATCH."""
    root = C.DATA_ROOT / C.CATEGORY
    scratch = sorted((root / "test" / C.DEFECT).glob("*.png"))
    good = sorted((root / "train" / "good").glob("*.png")) + sorted((root / "test" / "good").glob("*.png"))
    if not scratch or not good:
        raise FileNotFoundError(
            f"Citra tidak ditemukan di {root}. Cek C.DATA_ROOT / C.CATEGORY / struktur folder.")
    rng = np.random.default_rng(seed)
    n_good = min(len(good), int(round(len(scratch) * C.GOOD_PER_SCRATCH)))
    idx = np.sort(rng.choice(len(good), n_good, replace=False))
    good = [good[i] for i in idx]
    return [(p, 0) for p in good] + [(p, 1) for p in scratch]


def load_gt(img_path, size=C.IMG_SIZE):
    """Mask ground truth (0/255) di-resize dengan INTER_AREA agar garis tipis tidak hilang."""
    m = cv2.imread(str(gt_mask_path(img_path)), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA)
    return ((m >= 40) * 255).astype(np.uint8)


def gt_mask_path(img_path):
    return C.DATA_ROOT / C.CATEGORY / "ground_truth" / C.DEFECT / (img_path.stem + "_mask.png")


# ---------- 7. Analisis satu citra (dipakai dashboard) ----------
def analyze(img_u8, bundle, heat_thr=None):
    f = normalize(img_u8)
    b = gaussian(f)
    edge, thr = canny(b)
    _, _, mag, _ = sobel(b)
    x = extract_features(img_u8, bundle.get("feature_mode"))[None]
    score = float(bundle["clf"].decision_function(x)[0])   # f(x) = w.x + b ; >0 -> goresan
    patch_clf = bundle.get("patch_clf")
    obj = object_mask(b)
    hm = scratch_heatmap(img_u8, patch_clf) if patch_clf is not None else None
    mask = mask_from_components(obj, edge, hm, heat_thr)
    return dict(norm=f, blur=b, edge=edge, grad=mag, thr=thr, score=score,
                label=int(score > 0), mask=mask, obj=obj, heat=hm,
                area_pct=area_percent(mask, obj),
                heat_thr=C.HEAT_THR if heat_thr is None else heat_thr)
