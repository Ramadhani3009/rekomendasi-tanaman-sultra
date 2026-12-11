"""Basis pengetahuan dan mesin inferensi: Forward Chaining + Certainty Factor.

Sumber aturan: tabel dosis pupuk 17 kabupaten/kota Sulawesi Tenggara (lihat data/dosis_sultra.csv
dan DATA_SOURCES.md). Satu aturan per tanaman (R1-R8) + aturan tambahan (R9, R10).
"""
import pandas as pd

# CF kepercayaan terhadap sumber aturan (asumsi, dibahas di paper):
# 0.90 = tabel mencantumkan status P/K; 0.80 = status P/K tidak dicantumkan di tabel.
CF_ATURAN_BERSTATUS = 0.90
CF_ATURAN_TANPA_STATUS = 0.80
AMBANG_KANDIDAT = 0.05   # kandidat dengan CF di bawah ini diabaikan
AMBANG_RENDAH = 0.60     # CF gabungan di bawah ini -> peringatan (R9)

NAMA_INDONESIA = {
    "coffee": "Kopi", "coconut": "Kelapa", "orange": "Jeruk", "mango": "Mangga",
    "banana": "Pisang", "papaya": "Pepaya", "watermelon": "Semangka", "muskmelon": "Melon",
}


def gabung_cf(cf1, cf2):
    """Gabungan dua bukti positif untuk kesimpulan yang sama: CF1 + CF2 * (1 - CF1)."""
    return cf1 + cf2 * (1 - cf1)


def daftar_kabupaten(path="data/dosis_sultra.csv"):
    return sorted(pd.read_csv(path)["kabupaten"].unique())


def muat_basis_pengetahuan(path="data/dosis_sultra.csv", kabupaten="Konawe Selatan",
                           cf_berstatus=CF_ATURAN_BERSTATUS, cf_tanpa_status=CF_ATURAN_TANPA_STATUS):
    df = pd.read_csv(path)
    df = df[df["kabupaten"] == kabupaten]
    if df.empty:
        raise ValueError(f"Kabupaten tidak ditemukan: {kabupaten}")
    aturan = []
    for i, baris in enumerate(df.to_dict("records"), start=1):
        berstatus = baris["status_P"] in ("Sedang", "Rendah", "Tinggi")
        kondisi = f"tanaman_kandidat = {baris['label_model']}"
        if berstatus:
            kondisi += f" DAN status P = {baris['status_P']} DAN status K = {baris['status_K']} ({kabupaten})"
        aturan.append({
            "id": f"R{i}",
            "label": baris["label_model"],
            "kondisi": kondisi,
            "cf_aturan": cf_berstatus if berstatus else cf_tanpa_status,
            "dosis": baris.to_dict() if hasattr(baris, "to_dict") else baris,
        })
    return aturan


def forward_chaining(kandidat, aturan, ambang_kandidat=AMBANG_KANDIDAT, ambang_rendah=AMBANG_RENDAH):
    """kandidat: dict {label_tanaman: CF_gabungan_model}.

    Fakta awal = kandidat tanaman. Aturan R1-R8 menyala bila fakta cocok dan menghasilkan
    fakta baru 'rekomendasi'. Aturan R9 menyala bila CF tertinggi rendah, R10 bila ada kandidat
    lain dengan CF yang dekat. Iterasi berhenti ketika tidak ada fakta baru.
    Mengembalikan (daftar rekomendasi urut CF, daftar peringatan, jejak aturan yang menyala).
    """
    fakta = {("kandidat", k): v for k, v in kandidat.items() if v >= ambang_kandidat}
    jejak, sudah_menyala = [], set()
    ada_baru = True
    while ada_baru:
        ada_baru = False
        for r in aturan:
            kunci = ("kandidat", r["label"])
            if r["id"] in sudah_menyala or kunci not in fakta:
                continue
            cf_akhir = fakta[kunci] * r["cf_aturan"]
            fakta[("rekomendasi", r["label"])] = cf_akhir
            sudah_menyala.add(r["id"])
            jejak.append(f"{r['id']}: JIKA {r['kondisi']} (CF {fakta[kunci]:.2f}) "
                         f"MAKA rekomendasi {NAMA_INDONESIA[r['label']]}, CF = {fakta[kunci]:.2f} x {r['cf_aturan']:.2f} = {cf_akhir:.2f}")
            ada_baru = True

    rekom = sorted(
        ((k[1], v) for k, v in fakta.items() if k[0] == "rekomendasi"),
        key=lambda x: -x[1])
    peringatan = []
    if rekom and rekom[0][1] < ambang_rendah:
        peringatan.append("R9: CF tertinggi di bawah ambang, keyakinan sistem rendah. Konsultasikan ke penyuluh pertanian.")
        jejak.append("R9 menyala: keyakinan rendah")
    if len(rekom) > 1 and rekom[0][1] - rekom[1][1] < 0.15:
        peringatan.append("R10: dua tanaman teratas hampir sama skornya, pertimbangkan keduanya.")
        jejak.append("R10 menyala: dua kandidat berdekatan")
    return rekom, peringatan, jejak