"""Aplikasi Streamlit: Rekomendasi Tanaman Sultra (QDA + Nearest Centroid + Forward Chaining + CF).
Jalankan:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from pipeline import muat_model, rekomendasikan
from rules import (muat_basis_pengetahuan, daftar_kabupaten, CF_ATURAN_BERSTATUS, CF_ATURAN_TANPA_STATUS,
                   AMBANG_KANDIDAT, AMBANG_RENDAH)

st.set_page_config(page_title="Rekomendasi Tanaman Sultra", page_icon="🌱", layout="wide")


@st.cache_resource
def muat_semua():
    return muat_model()


qda, nc = muat_semua()

st.title("🌱 Rekomendasi Tanaman Perkebunan dan Hortikultura Sulawesi Tenggara")
st.caption("QDA + Nearest Centroid → Forward Chaining + Certainty Factor. Dosis pupuk: tabel rekomendasi Kementan per kabupaten/kota Sulawesi Tenggara.")

# ---------- Panel samping: parameter yang boleh diubah ----------
with st.sidebar:
    st.header("Lokasi")
    kab_list = daftar_kabupaten()
    kabupaten = st.selectbox("Kabupaten/Kota", kab_list, index=kab_list.index("Konawe Selatan"))
    st.header("Parameter aturan")
    cf_s = st.slider("CF aturan (tabel mencantumkan status P/K)", 0.0, 1.0, CF_ATURAN_BERSTATUS, 0.05)
    cf_t = st.slider("CF aturan (status P/K tidak dicantumkan)", 0.0, 1.0, CF_ATURAN_TANPA_STATUS, 0.05)
    amb_k = st.slider("Ambang kandidat (CF minimum)", 0.0, 0.5, AMBANG_KANDIDAT, 0.01)
    amb_r = st.slider("Ambang peringatan keyakinan rendah (R9)", 0.0, 1.0, AMBANG_RENDAH, 0.05)
    st.caption("Mengubah nilai ini langsung mengubah hasil di sebelah kanan.")

# ---------- Masukan ----------
st.subheader("Masukan kondisi lahan")
k1, k2, k3 = st.columns(3)
with k1:
    N = st.slider("Nitrogen (N)", 0, 140, 50)
    P = st.slider("Fosfor (P)", 5, 145, 50)
    K = st.slider("Kalium (K)", 5, 205, 50)
with k2:
    suhu = st.slider("Suhu (°C)", 8.0, 44.0, 25.0, 0.5)
    lembap = st.slider("Kelembapan (%)", 14.0, 100.0, 70.0, 0.5)
with k3:
    ph = st.slider("pH tanah", 3.5, 9.9, 6.5, 0.1)
    hujan = st.slider("Curah hujan (mm)", 20.0, 300.0, 100.0, 1.0)

masukan = {"N": N, "P": P, "K": K, "temperature": suhu, "humidity": lembap, "ph": ph, "rainfall": hujan}

aturan = muat_basis_pengetahuan(kabupaten=kabupaten, cf_berstatus=cf_s, cf_tanpa_status=cf_t)
hasil, peringatan, jejak = rekomendasikan(masukan, qda, nc, aturan, amb_k, amb_r)

# ---------- Keluaran ----------
st.divider()
if not hasil:
    st.error("Tidak ada tanaman yang melewati ambang kandidat. Turunkan ambang di panel samping.")
    st.stop()

utama = hasil[0]
st.subheader(f"Rekomendasi utama: {utama['tanaman']}")
st.metric("Certainty Factor akhir", f"{utama['cf']:.2f}")
for p in peringatan:
    st.warning(p)

d = utama["dosis"]
st.markdown(f"**Dosis pupuk (kg/ha), {kabupaten}**")
dosis = {"Urea": d["urea"], "SP-36": d["sp36"], "KCl": d["kcl"], "NPK 15-10-12": d["npk_15_10_12"]}
for nama, kolom in [("Kieserite", "kieserite"), ("ZA", "za"), ("Dolomit", "dolomit"),
                    ("Urea (pasangan NPK)", "urea_majemuk"), ("KCl (pasangan NPK)", "kcl_majemuk"),
                    ("Kieserite (pasangan NPK)", "kieserite_majemuk")]:
    if d[kolom] > 0:
        dosis[nama] = d[kolom]
st.dataframe(pd.DataFrame([dosis]), hide_index=True, width="stretch")
st.caption(f"Status P/K tabel: P {d['status_P']}, K {d['status_K']}. Sumber: {d['sumber']}.")

st.subheader("Semua kandidat")
tabel = pd.DataFrame([{"Tanaman": h["tanaman"], "Skor QDA": round(h["cf_qda"], 3),
                       "Skor Nearest Centroid": round(h["cf_nc"], 3),
                       "CF akhir": round(h["cf"], 3)} for h in hasil])
st.dataframe(tabel, hide_index=True, width="stretch")

with st.expander("Jejak aturan Forward Chaining"):
    for j in jejak:
        st.write("• " + j)