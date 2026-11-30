import pandas as pd

df = pd.read_csv("data/raw/Crop_recommendation.csv")

print("Jumlah baris dan kolom:", df.shape)
print()
print("Nama kolom:", list(df.columns))
print()
print("Jumlah data per tanaman:")
print(df["label"].value_counts())
print()
print("Cek data kosong:")
print(df.isnull().sum())