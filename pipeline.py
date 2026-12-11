"""Menghubungkan model ML (QDA dan Nearest Centroid) dengan Forward Chaining + CF."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from rules import muat_basis_pengetahuan, forward_chaining, gabung_cf, NAMA_INDONESIA

SUHU_SOFTMAX = 1.0  # temperatur untuk mengubah jarak Nearest Centroid menjadi skor


def muat_model(path_qda="models/QDA.pkl", path_nc="models/Nearest_Centroid.pkl"):
    return joblib.load(path_qda), joblib.load(path_nc)


def probabilitas_qda(model, X):
    return dict(zip(model.classes_, model.predict_proba(X)[0]))


def probabilitas_nc(model, X):
    """Nearest Centroid tidak punya predict_proba -> softmax dari -jarak ke centroid."""
    skala = model.named_steps["standardscaler"]
    nc = model.named_steps["nearestcentroid"]
    jarak = pairwise_distances(skala.transform(X), nc.centroids_)[0]
    z = -jarak / SUHU_SOFTMAX
    z = np.exp(z - z.max())
    return dict(zip(nc.classes_, z / z.sum()))


def rekomendasikan(masukan, qda, nc, aturan, ambang_kandidat=0.05, ambang_rendah=0.60):
    """masukan: dict {N, P, K, temperature, humidity, ph, rainfall}."""
    kolom = list(qda.feature_names_in_)
    X = pd.DataFrame([[masukan[k] for k in kolom]], columns=kolom)
    p_qda, p_nc = probabilitas_qda(qda, X), probabilitas_nc(nc, X)

    # Dua model memberi bukti untuk tanaman yang sama -> skor dirata-ratakan.
    # (Rumus CF1 + CF2(1 - CF1) tidak dipakai karena jenuh ke 1,0 bila salah satu model sangat yakin.)
    kandidat = {k: (p_qda.get(k, 0.0) + p_nc.get(k, 0.0)) / 2 for k in p_qda}
    rekom, peringatan, jejak = forward_chaining(kandidat, aturan, ambang_kandidat, ambang_rendah)

    hasil = []
    for label, cf in rekom:
        r = next(a for a in aturan if a["label"] == label)
        hasil.append({"tanaman": NAMA_INDONESIA[label], "label": label, "cf": cf,
                      "cf_qda": p_qda[label], "cf_nc": p_nc[label], "dosis": r["dosis"]})
    return hasil, peringatan, jejak


if __name__ == "__main__":
    qda, nc = muat_model()
    aturan = muat_basis_pengetahuan()
    contoh = {"N": 20, "P": 130, "K": 200, "temperature": 22, "humidity": 80, "ph": 6.0, "rainfall": 70}
    hasil, peringatan, jejak = rekomendasikan(contoh, qda, nc, aturan)
    for h in hasil[:3]:
        print(f"{h['tanaman']}: CF {h['cf']:.2f}")
    print("\n".join(jejak))
    print(peringatan)