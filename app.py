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

HISTORY = C.OUT_DIR / "history.csv"


@st.cache_resource
def load_model():
    p = C.OUT_DIR / "model.joblib"
    return joblib.load(p) if p.exists() else None


def heat_rgb(img_u8, hm):
    """Heatmap skor patch-SVM ditumpuk pada citra (merah = skor goresan tinggi)."""
    h = cv2.normalize(hm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    col = cv2.cvtColor(cv2.applyColorMap(h, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 0.5, col, 0.5, 0)


bundle = load_model()
if bundle is None:
    st.error("Model belum ada. Jalankan dulu:  python 02_latih_evaluasi.py")
    st.stop()

up = st.sidebar.file_uploader("Unggah citra permukaan logam (JPG/PNG)", type=["jpg", "jpeg", "png"])
st.sidebar.markdown(f"**Model:** SVM {bundle['cfg']['kernel']}, C={bundle['cfg']['C']}  \n"
                    f"**Fitur:** HOG ({bundle['feature_mode']})  \n**Ukuran:** {bundle['img_size']}px")

tabs = st.tabs(["Citra asli vs proses", "Prediksi", "Area goresan", "Confusion matrix", "Histori pengujian"])

res = img = None
if up is not None:
    try:
        img = P.load_gray_bytes(up.getvalue(), bundle["img_size"])
        res = P.analyze(img, bundle)
    except Exception as e:                      # file rusak / bukan citra
        st.sidebar.error(f"Gagal memproses citra: {e}")
        res = None

with tabs[0]:
    if res is None:
        st.info("Unggah citra di panel kiri.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.image(img, caption="Citra asli (grayscale, resize)", use_container_width=True)
        c2.image(res["blur"], caption="Normalisasi + Gaussian", clamp=True, use_container_width=True)
        c3.image(res["grad"] / max(1e-9, res["grad"].max()), caption="Magnitudo gradien Sobel",
                 clamp=True, use_container_width=True)
        c4.image(res["edge"], caption=f"Tepi Canny (T_low={res['thr'][0]}, T_high={res['thr'][1]})",
                 use_container_width=True)

with tabs[1]:
    if res is None:
        st.info("Unggah citra di panel kiri.")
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
        st.info("Unggah citra di panel kiri.")
    else:
        ov = P.overlay(img, res["mask"])
        c1, c2 = st.columns(2)
        c1.image(ov, caption="Mask goresan (merah)", use_container_width=True)
        if res["heat"] is not None:
            c2.image(heat_rgb(img, res["heat"]), caption="Heatmap skor patch-SVM", use_container_width=True)
        area = res["area_pct"] if res["label"] == 1 else 0.0
        st.metric("Area goresan (% dari area objek)", f"{area:.2f} %")
        st.caption("Area hanya dilaporkan jika klasifikasi = goresan. Metode tepi klasik: hasilnya perkiraan.")
        if st.button("Simpan hasil ke histori"):
            row = dict(waktu=dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), file=up.name,
                       keputusan="goresan" if res["label"] else "bagus", skor=round(res["score"], 4),
                       area_pct=round(area, 3))
            C.OUT_DIR.mkdir(exist_ok=True)
            df = pd.concat([pd.read_csv(HISTORY), pd.DataFrame([row])]) if HISTORY.exists() \
                else pd.DataFrame([row])
            df.to_csv(HISTORY, index=False)
            st.success("Tersimpan di histori.")

with tabs[3]:
    cm_img = C.OUT_DIR / "confusion_matrix.png"
    if cm_img.exists():
        c1, c2 = st.columns([1, 1])
        c1.image(str(cm_img), caption="Confusion matrix (cross-validation)", use_container_width=True)
        mp = C.OUT_DIR / "metrics.json"
        if mp.exists():
            m = json.load(open(mp))
            c2.table(pd.DataFrame({"Metrik": ["Akurasi", "Presisi", "Recall", "F1", "AUC"],
                                   "Nilai": [round(m[k], 3) for k in ["akurasi", "presisi", "recall", "F1", "AUC"]]}))
        tb = C.OUT_DIR / "cv_tabel.csv"
        if tb.exists():
            st.write("Perbandingan konfigurasi SVM:")
            st.dataframe(pd.read_csv(tb).round(3))
    else:
        st.info("Belum ada hasil evaluasi. Jalankan 02_latih_evaluasi.py.")

with tabs[4]:
    if HISTORY.exists():
        df = pd.read_csv(HISTORY)
        st.dataframe(df, use_container_width=True)
        st.download_button("Unduh histori (CSV)", df.to_csv(index=False).encode("utf-8"),
                           file_name="histori_pengujian.csv", mime="text/csv")
    else:
        st.info("Belum ada histori. Simpan hasil dari tab 'Area goresan'.")
