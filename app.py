"""Dashboard Streamlit. Jalankan:  streamlit run app.py   (setelah 02_latih_evaluasi.py selesai)."""
import datetime as dt
import json

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import pipeline as P

st.set_page_config(page_title="Inspeksi Goresan Logam", layout="wide")
st.title("Inspeksi Goresan Permukaan Logam Berbasis Citra")
st.caption("Canny + HOG + SVM. Prototipe indikatif pada dataset MVTec AD, bukan sertifikasi alat. "
           "Area goresan dalam piksel/persen (tanpa skala mm).")

if not hasattr(P, "mask_from_components"):
    st.error(
        "Modul `pipeline` yang aktif masih versi lama (fungsi `mask_from_components` tidak ditemukan). "
        "Streamlit tidak memuat ulang module yang sudah di-import.  \n"
        "**Offline:** hentikan server dengan Ctrl+C, lalu jalankan lagi "
        "`python -m streamlit run app.py`.  \n"
        "**Online:** buka **Manage app → Reboot app**, lalu refresh browser."
    )
    st.stop()

MODEL_PATH = C.OUT_DIR / "model.joblib"


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


def model_token():
    return MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else 0.0


bundle = load_model()
if bundle is None:
    st.error("Model belum ada. Jalankan dulu:  python 02_latih_evaluasi.py")
    st.stop()


@st.cache_data(show_spinner="Menganalisis citra (heatmap patch-SVM)...", max_entries=16)
def analyze_base(data: bytes, size: int, token: float):
    """Tahap mahal (fitur, skor SVM, objek, heatmap) dihitung sekali per unggahan.
    `token` = mtime model, agar cache batal bila model diperbarui."""
    img = P.load_gray_bytes(data, size)
    f = P.normalize(img)
    b = P.gaussian(f)
    edge, thr = P.canny(b)
    _, _, mag, _ = P.sobel(b)
    x = P.extract_features(img, bundle.get("feature_mode"))[None]
    score = float(bundle["clf"].decision_function(x)[0])
    patch_clf = bundle.get("patch_clf")
    obj = P.object_mask(b)
    hm = P.scratch_heatmap(img, patch_clf) if patch_clf is not None else None
    return dict(img=img, norm=f, blur=b, edge=edge, grad=mag, thr=thr, score=score,
                label=int(score > 0), obj=obj, heat=hm)


def heat_rgb(img_u8, hm):
    """Heatmap skor patch-SVM ditumpuk pada citra (merah = skor goresan tinggi)."""
    h = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    col = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 0.5, col, 0.5, 0)


if "history" not in st.session_state:
    st.session_state.history = []

source = st.sidebar.radio("Sumber citra", ["Unggah file", "Kamera"])
if source == "Unggah file":
    up = st.sidebar.file_uploader("Unggah citra permukaan logam (JPG/PNG/WEBP/BMP)",
                                  type=["jpg", "jpeg", "png", "webp", "bmp"])
else:
    up = st.sidebar.camera_input("Ambil foto permukaan logam")

heat_thr = st.sidebar.slider(
    "Ambang heatmap patch-SVM", -2.0, 2.0, float(C.HEAT_THR), 0.1,
    help="Turunkan bila mask kosong, naikkan bila mask melebar ke struktur logam (alur/lubang).")

st.sidebar.markdown(f"**Model:** SVM {bundle['cfg']['kernel']}, C={bundle['cfg']['C']}  \n"
                    f"**Fitur:** HOG ({bundle['feature_mode']})  \n**Ukuran:** {bundle['img_size']}px")

tabs = st.tabs(["Citra asli vs proses", "Prediksi", "Area goresan", "Confusion matrix", "Histori pengujian"])

base = res = img = None
file_name = "citra"
if up is not None:
    file_name = getattr(up, "name", None) or "kamera.png"
    try:
        base = analyze_base(up.getvalue(), bundle["img_size"], model_token())
        img = base["img"]
        res = dict(base)
        res["mask"] = P.mask_from_components(base["obj"], base["edge"], base["heat"], heat_thr)
        res["area_pct"] = P.area_percent(res["mask"], base["obj"])
        res["heat_thr"] = heat_thr
    except Exception as e:                      # file rusak / bukan citra
        st.sidebar.error(f"Gagal memproses citra: {e}")
        base = res = None

with tabs[0]:
    if res is None:
        st.info("Pilih sumber citra di panel kiri (unggah file atau kamera).")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.image(img, caption="Citra asli (grayscale, resize)", width="stretch")
        c2.image(res["blur"], caption="Normalisasi + Gaussian", clamp=True, width="stretch")
        c3.image(res["grad"] / max(1e-9, res["grad"].max()), caption="Magnitudo gradien Sobel",
                 clamp=True, width="stretch")
        c4.image(res["edge"], caption=f"Tepi Canny (T_low={res['thr'][0]}, T_high={res['thr'][1]})",
                 width="stretch")

with tabs[1]:
    if res is None:
        st.info("Pilih sumber citra di panel kiri (unggah file atau kamera).")
    else:
        if res["label"] == 1:
            st.error("GORESAN TERDETEKSI")
        else:
            st.success("Tidak ada goresan (permukaan bagus)")
        c1, c2 = st.columns(2)
        c1.metric("Skor SVM  f(x) = w·x + b", f"{res['score']:.3f}")
        c2.metric("Keputusan", "Goresan (f > 0)" if res["label"] else "Bagus (f ≤ 0)")
        st.caption("Semakin positif skor, semakin jauh sampel dari batas keputusan ke sisi 'goresan'. "
                   "Skor dekat 0 = ragu-ragu.")

with tabs[2]:
    if res is None:
        st.info("Pilih sumber citra di panel kiri (unggah file atau kamera).")
    else:
        ov = P.overlay(img, res["mask"])
        c1, c2 = st.columns(2)
        c1.image(ov, caption="Mask goresan (merah)", width="stretch")
        if res["heat"] is not None:
            c2.image(heat_rgb(img, res["heat"]),
                     caption=f"Heatmap skor patch-SVM (ambang={res['heat_thr']:.1f})",
                     width="stretch")
        area = res["area_pct"] if res["label"] == 1 else 0.0
        st.metric("Area goresan (% dari area objek)", f"{area:.2f} %")
        st.caption("Area hanya dilaporkan jika klasifikasi = goresan. Metode tepi klasik: hasilnya perkiraan. "
                   "Geser ambang heatmap di sidebar bila mask terlalu kecil/melebar.")

        row = dict(waktu=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), file=file_name,
                   keputusan="goresan" if res["label"] else "bagus", skor=round(res["score"], 4),
                   area_pct=round(area, 3), ambang=round(res["heat_thr"], 2))
        stem = file_name.rsplit(".", 1)[0]
        ok, buf = cv2.imencode(".png", cv2.cvtColor(ov, cv2.COLOR_RGB2BGR))
        d1, d2 = st.columns(2)
        if ok:
            d1.download_button("Unduh mask (PNG)", buf.tobytes(),
                               file_name=f"mask_{stem}.png", mime="image/png")
        d2.download_button("Unduh ringkasan (CSV)", pd.DataFrame([row]).to_csv(index=False).encode("utf-8"),
                           file_name=f"ringkasan_{stem}.csv", mime="text/csv")
        if st.button("Simpan hasil ke histori"):
            st.session_state.history.append(row)
            st.success("Tersimpan di histori (berlaku selama sesi ini).")

with tabs[3]:
    cm_img = C.OUT_DIR / "confusion_matrix.png"
    if cm_img.exists():
        c1, c2 = st.columns([1, 1])
        c1.image(str(cm_img), caption="Confusion matrix (cross-validation)", width="stretch")
        mp = C.OUT_DIR / "metrics.json"
        if mp.exists():
            with open(mp) as f:
                m = json.load(f)
            c2.table(pd.DataFrame({"Metrik": ["Akurasi", "Presisi", "Recall", "F1", "AUC"],
                                   "Nilai": [round(m[k], 3) for k in ["akurasi", "presisi", "recall", "F1", "AUC"]]}))
        tb = C.OUT_DIR / "cv_tabel.csv"
        if tb.exists():
            st.write("Perbandingan konfigurasi SVM:")
            st.dataframe(pd.read_csv(tb).round(3))
    else:
        st.info("Belum ada hasil evaluasi. Jalankan 02_latih_evaluasi.py.")

with tabs[4]:
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, width="stretch")
        st.download_button("Unduh histori (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="histori_pengujian.csv", mime="text/csv")
        if st.button("Kosongkan histori"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info("Belum ada histori. Simpan hasil dari tab 'Area goresan'.")
