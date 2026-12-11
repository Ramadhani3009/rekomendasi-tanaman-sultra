# Rekomendasi Tanaman Perkebunan dan Hortikultura Sulawesi Tenggara

Proyek UAS Kecerdasan Buatan (EEA63032), Ramadhani3009.

Sistem sederhana yang merekomendasikan tanaman dan dosis pupuk untuk lahan di Sulawesi Tenggara. Dua model machine learning (**QDA** dan **Nearest Centroid**) memprediksi tanaman yang cocok. Hasilnya diteruskan ke komponen AI klasik, yaitu **Forward Chaining** dengan **Certainty Factor**, yang memilih dosis pupuk dari tabel rekomendasi Kementerian Pertanian untuk 17 kabupaten/kota di Sulawesi Tenggara.

## Alur sistem

```
Masukan lahan (N, P, K, suhu, kelembapan, pH, curah hujan)
        |
QDA + Nearest Centroid  ->  skor tiap tanaman (rata-rata dua model)
        |
Forward Chaining (aturan R1-R8 per tanaman, R9 keyakinan rendah, R10 kandidat berdekatan)
        |
Certainty Factor akhir = skor model x CF aturan
        |
Rekomendasi tanaman + dosis pupuk kabupaten terpilih + jejak aturan
```

## Isi repositori

| Berkas / folder | Fungsi |
|---|---|
| `data/raw/Crop_recommendation.csv` | Dataset Kaggle (data latih model) |
| `data/processed/tanaman_sultra.csv` | Data 8 tanaman terpilih |
| `data/dosis_sultra.csv` | Dosis pupuk 17 kabupaten x 8 tanaman (Kementan) |
| `latih_model.py` | Melatih dan mengevaluasi QDA dan Nearest Centroid |
| `rules.py` | Basis pengetahuan dan Forward Chaining + CF |
| `pipeline.py` | Menghubungkan model dengan aturan |
| `app.py` | Aplikasi Streamlit |
| `models/`, `reports/` | Model tersimpan, confusion matrix |
| `DATA_SOURCES.md`, `AI_USAGE.md` | Sumber data dan pernyataan penggunaan AI |

## Cara menjalankan

```
pip install pandas scikit-learn streamlit joblib
python latih_model.py      # opsional, melatih ulang model
python pipeline.py         # uji pipeline
streamlit run app.py       # buka http://localhost:8501
```

## Tanaman (8)

Kopi, kelapa, jeruk, mangga, pisang, pepaya, semangka, melon.

## Keterbatasan

- Dataset latih dari Kaggle bukan data lahan Sulawesi Tenggara, dan hasilnya sangat tinggi karena data bersih dan terpisah baik. Skor tinggi tidak menjamin ketepatan di lapangan.
- Nilai CF aturan (0,90 dan 0,80) dan suhu softmax Nearest Centroid adalah asumsi desain.
- Dosis pupuk bergantung pada tabel Kementan dan status hara per kabupaten, bukan analisis tanah lahan pengguna.
- Sistem adalah alat bantu, bukan pengganti penyuluh pertanian.

## Status

- [x] Repositori
- [x] Dataset
- [x] Model (QDA, Nearest Centroid)
- [x] Aturan (Forward Chaining + CF)
- [x] Aplikasi Streamlit
- [ ] Uji kewajaran dengan data iklim Sulawesi Tenggara
- [ ] Paper, poster, presentasi

Lisensi: MIT. Dataset: Apache 2.0 (lihat `DATA_SOURCES.md`).