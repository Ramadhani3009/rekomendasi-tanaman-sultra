"""Aplikasi Streamlit: Rekomendasi Tanaman Sultra (QDA + Nearest Centroid + Forward Chaining + CF).
Jalankan:  streamlit run app.py
"""
import pandas as pd
import streamlit as st

from pipeline import muat_model, rekomendasikan
from rules import (muat_basis_pengetahuan, daftar_kabupaten, CF_ATURAN_BERSTATUS, CF_ATURAN_TANPA_STATUS,
                   AMBANG_KANDIDAT, AMBANG_RENDAH, NAMA_INDONESIA)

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

tab_rek, tab_data, tab_etika = st.tabs(["Rekomendasi", "Dataset", "Etika dan keterbatasan"])

# =====================================================================
# TAB 1: Rekomendasi
# =====================================================================
with tab_rek:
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

    st.divider()
    if not hasil:
        st.error("Tidak ada tanaman yang melewati ambang kandidat. Turunkan ambang di panel samping.")
    else:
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

# =====================================================================
# TAB 2: Dataset
# =====================================================================
with tab_data:
    st.subheader("Dataset yang dipakai")


    @st.cache_data
    def muat_data_latih():
        df = pd.read_csv("data/processed/tanaman_sultra.csv")
        df["tanaman"] = df["label"].map(NAMA_INDONESIA).fillna(df["label"])
        return df


    @st.cache_data
    def muat_data_dosis():
        return pd.read_csv("data/dosis_sultra.csv")


    st.markdown(
        "**1. Data latih model (ML).** *Crop Recommendation Dataset* (Atharva Ingle, Kaggle, lisensi Apache 2.0). "
        "Dari 22 jenis tanaman pada data asli, dipakai 8 komoditas yang relevan untuk Sulawesi Tenggara, "
        "masing-masing 100 baris. Data ini **bukan** data lahan Sulawesi Tenggara."
    )
    try:
        df = muat_data_latih()
        fitur = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Jumlah baris", len(df))
        m2.metric("Jumlah fitur", len(fitur))
        m3.metric("Jumlah kelas", df["label"].nunique())
        m4.metric("Pembagian latih/uji", "640 / 160")

        pilih = st.multiselect("Tampilkan tanaman", sorted(df["tanaman"].unique()), default=sorted(df["tanaman"].unique()))
        tampil_df = df[df["tanaman"].isin(pilih)].drop(columns=["label"])
        st.dataframe(tampil_df, hide_index=True, width="stretch", height=300)
        st.download_button("Unduh data yang ditampilkan (CSV)", tampil_df.to_csv(index=False).encode("utf-8"),
                           "tanaman_sultra_terpilih.csv", "text/csv")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Jumlah baris per tanaman**")
            st.bar_chart(df["tanaman"].value_counts())
        with c2:
            fitur_pilih = st.selectbox("Rata-rata fitur per tanaman", fitur, index=3)
            st.bar_chart(df.groupby("tanaman")[fitur_pilih].mean())

        with st.expander("Statistik ringkas semua fitur"):
            st.dataframe(df[fitur].describe().round(2), width="stretch")
        st.caption("Satuan N, P, K pada data Kaggle adalah nilai relatif dari data asli, bukan satuan uji tanah Sulawesi Tenggara.")
    except FileNotFoundError:
        st.error("Berkas data/processed/tanaman_sultra.csv tidak ditemukan. Jalankan simpan_data_olahan.py terlebih dahulu.")

    st.divider()
    st.markdown(
        "**2. Tabel dosis pupuk (basis pengetahuan aturan).** Disusun dari tabel rekomendasi pupuk N, P, dan K "
        "Kementerian Pertanian (Balai Penelitian Tanah) untuk 17 kabupaten/kota Sulawesi Tenggara. "
        "Dipakai oleh Forward Chaining, bukan untuk melatih model."
    )
    try:
        dosis_df = muat_data_dosis()
        f1, f2 = st.columns(2)
        pilih_kab = f1.selectbox("Kabupaten/Kota", ["Semua"] + sorted(dosis_df["kabupaten"].unique()), key="kab_dosis")
        pilih_tan = f2.selectbox("Tanaman", ["Semua"] + sorted(dosis_df["tanaman"].str.replace(r" \(.*\)", "", regex=True).unique()), key="tan_dosis")
        dd = dosis_df.copy()
        if pilih_kab != "Semua":
            dd = dd[dd["kabupaten"] == pilih_kab]
        if pilih_tan != "Semua":
            dd = dd[dd["tanaman"].str.startswith(pilih_tan)]
        st.dataframe(dd.drop(columns=["label_model"]), hide_index=True, width="stretch", height=300)
        st.caption(f"{len(dosis_df)} baris = 17 kabupaten/kota × 8 tanaman. Satuan dosis: kg/ha. "
                   "Semangka dan melon pada sumbernya tidak mencantumkan status P dan K.")
    except FileNotFoundError:
        st.error("Berkas data/dosis_sultra.csv tidak ditemukan.")

# =====================================================================
# TAB 3: Etika dan keterbatasan
# =====================================================================
with tab_etika:
    st.subheader("Etika, risiko, dan keterbatasan")
    st.info("Sistem ini alat bantu keputusan, bukan pengganti penyuluh pertanian atau uji tanah di lahan.")
    e1, e2 = st.columns(2)
    with e1:
        st.markdown("#### Bias data")
        st.write("Model dilatih dari data publik Kaggle yang bukan berasal dari Sulawesi Tenggara. "
                 "Hanya 8 komoditas yang tercakup, sehingga tanaman lain tidak pernah direkomendasikan.")
        st.markdown("#### Risiko salah rekomendasi")
        st.write("Rekomendasi yang keliru dapat membuang biaya pupuk atau menurunkan hasil panen. "
                 "Peringatan R9 (keyakinan rendah) dan R10 (dua kandidat hampir seimbang) ditampilkan agar pengguna berhati-hati.")
        st.markdown("#### Transparansi")
        st.write("Skor tiap model, nilai Certainty Factor, dan jejak aturan Forward Chaining ditampilkan. "
                 "Parameter aturan dapat diubah di panel samping.")
    with e2:
        st.markdown("#### Privasi")
        st.write("Sistem tidak meminta atau menyimpan data pribadi. Masukan hanya berupa kondisi lahan.")
        st.markdown("#### Keterbatasan")
        st.write("Akurasi uji 1,00 tidak boleh dibaca sebagai kinerja di lapangan: data Kaggle bersih, kelasnya terpisah jelas, "
                 "dan data uji satu sumber dengan data latih. Nilai CF aturan (0,90 dan 0,80) dan skala skor Nearest Centroid adalah "
                 "asumsi desain. Status hara mengikuti tabel kabupaten, bukan analisis tiap lahan. Belum ada uji lapangan.")
        st.markdown("#### Keterkaitan SDGs")
        st.write("**SDG 2 (Tanpa Kelaparan):** membantu pemilihan komoditas dan dosis pupuk yang lebih tepat. "
                 "**SDG 12 (Konsumsi dan Produksi Bertanggung Jawab):** mendorong pemupukan sesuai kebutuhan agar tidak berlebihan.")
    st.caption("Pernyataan penggunaan AI tersedia di berkas AI_USAGE.md pada repositori.")