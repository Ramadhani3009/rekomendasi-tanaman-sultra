import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
from sklearn.neighbors import NearestCentroid
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Baca data dan saring 8 tanaman Sultra
TANAMAN = ["coconut", "coffee", "banana", "mango",
           "papaya", "orange", "watermelon", "muskmelon"]

df = pd.read_csv("data/raw/Crop_recommendation.csv")
df = df[df["label"].isin(TANAMAN)].reset_index(drop=True)
print("Ukuran data setelah disaring:", df.shape)

X = df.drop(columns="label")   # fitur: N, P, K, suhu, dst
y = df["label"]                # jawaban: nama tanaman

# 2. Bagi data latih (80%) dan data uji (20%)
X_latih, X_uji, y_latih, y_uji = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# 3. Dua model yang dibandingkan
model_dict = {
    "QDA": make_pipeline(StandardScaler(),
                         QuadraticDiscriminantAnalysis(reg_param=0.1)),
    "Nearest Centroid": make_pipeline(StandardScaler(), NearestCentroid()),
}

os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 4. Latih dan evaluasi tiap model
for nama, model in model_dict.items():
    print("\n" + "=" * 60)
    print("MODEL:", nama)
    print("=" * 60)

    # Validasi silang 5-fold pada data latih
    skor = cross_val_score(model, X_latih, y_latih, cv=kfold, scoring="f1_macro")
    print(f"Validasi silang 5-fold (F1 macro): {skor.mean():.4f} +/- {skor.std():.4f}")

    # Latih lalu uji pada data uji
    model.fit(X_latih, y_latih)
    prediksi = model.predict(X_uji)
    print(f"Akurasi data uji: {accuracy_score(y_uji, prediksi):.4f}")

    print("\nPresisi, recall, F1 per tanaman:")
    print(classification_report(y_uji, prediksi, digits=3))

    # Confusion matrix
    label = sorted(TANAMAN)
    cm = confusion_matrix(y_uji, prediksi, labels=label)
    cm_df = pd.DataFrame(cm, index=label, columns=label)
    print("Confusion matrix (baris = asli, kolom = tebakan):")
    print(cm_df)
    cm_df.to_csv(f"reports/confusion_{nama.replace(' ', '_')}.csv")

    # Simpan model
    joblib.dump(model, f"models/{nama.replace(' ', '_')}.pkl")

print("\nSelesai. Model tersimpan di folder models/")