import os
import pandas as pd

TANAMAN = ["coconut", "coffee", "banana", "mango", "papaya", "orange", "watermelon", "muskmelon"]

df = pd.read_csv("data/raw/Crop_recommendation.csv")
df = df[df["label"].isin(TANAMAN)]

os.makedirs("data/processed", exist_ok=True)
df.to_csv("data/processed/tanaman_sultra.csv", index=False)
print("Tersimpan:", df.shape, "-> data/processed/tanaman_sultra.csv")
print(df["label"].value_counts())