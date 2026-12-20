"""Train both models and save them to models/.

Run once:  python train.py
Creates:   models/crop_model.pkl, models/yield_model.pkl, models/metadata.json
"""
import json
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------
# 1. Crop recommendation (classification)
# ---------------------------------------------------------------
crop_df = pd.read_csv("data/crop_recommendation.csv")
CROP_FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

# .to_numpy() so the model is trained on plain arrays, the same thing the API sends (no pandas at runtime)
X = crop_df[CROP_FEATURES].to_numpy()
y = crop_df["label"]
# 80% to learn from, 20% held back to test; stratify keeps every crop in both parts
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

crop_model = RandomForestClassifier(n_estimators=100, max_depth=15, random_state=42)
crop_model.fit(X_train, y_train)
crop_accuracy = accuracy_score(y_test, crop_model.predict(X_test))
print(f"Crop model accuracy: {crop_accuracy:.2%}")

# ---------------------------------------------------------------
# 2. Yield prediction (regression)
# ---------------------------------------------------------------
yield_df = pd.read_csv("data/crop_yield.csv")
# The raw file has padded text like "Kharif     ", so trim every text column
for col in ["Crop", "Season", "State"]:
    yield_df[col] = yield_df[col].str.strip()

TEXT_COLS = ["Crop", "Season", "State"]
NUM_COLS = ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]

# Column order the API must follow: Crop, Season, State, Area, Annual_Rainfall, Fertilizer, Pesticide
X = yield_df[TEXT_COLS + NUM_COLS].to_numpy()
y = yield_df["Yield"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# One-hot encoding turns "Rice" into a 0/1 column the forest can use.
# Doing it inside the Pipeline means the API can send raw text and the model handles it.
# Columns are picked by position (0-2 text, 3-6 numbers) because the API sends a plain array, not a DataFrame.
preprocess = ColumnTransformer([
    ("text", OneHotEncoder(handle_unknown="ignore"), [0, 1, 2]),
    ("numbers", "passthrough", [3, 4, 5, 6]),
])
yield_model = Pipeline([
    ("preprocess", preprocess),
    ("forest", RandomForestRegressor(n_estimators=100, max_depth=20, min_samples_leaf=2, random_state=42, n_jobs=-1)),
])
yield_model.fit(X_train, y_train)
yield_r2 = r2_score(y_test, yield_model.predict(X_test))
print(f"Yield model R2: {yield_r2:.3f}")

# ---------------------------------------------------------------
# 3. Link the two datasets: recommendation name -> yield-data name
# ---------------------------------------------------------------
yield_crops = sorted(yield_df["Crop"].unique())
# Same crop, different name in the two datasets (English vs Indian name)
ALIASES = {
    "chickpea": "Gram",
    "pigeonpeas": "Arhar/Tur",
    "mungbean": "Moong(Green Gram)",
    "blackgram": "Urad",
    "lentil": "Masoor",
    "mothbeans": "Moth",
    "cotton": "Cotton(lint)",
}
lower_lookup = {name.lower(): name for name in yield_crops}  # case-insensitive match, e.g. rice -> Rice
crop_name_map = {}
for crop in sorted(crop_df["label"].unique()):
    match = ALIASES.get(crop) or lower_lookup.get(crop)
    if match:
        crop_name_map[crop] = match
print(f"Crops with yield data: {len(crop_name_map)} of {crop_df['label'].nunique()}")

# ---------------------------------------------------------------
# 4. Save models (compressed) and metadata for the API and frontend
# ---------------------------------------------------------------
joblib.dump(crop_model, "models/crop_model.pkl", compress=3)
joblib.dump(yield_model, "models/yield_model.pkl", compress=3)

metadata = {
    "crops": sorted(crop_df["label"].unique()),
    "yield_crops": yield_crops,
    "seasons": sorted(yield_df["Season"].unique()),
    "states": sorted(yield_df["State"].unique()),
    "crop_name_map": crop_name_map,
    "scores": {"crop_accuracy": round(crop_accuracy, 4), "yield_r2": round(yield_r2, 4)},
    "rows": {"crop": len(crop_df), "yield": len(yield_df)},
}
with open("models/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

for name in ["crop_model.pkl", "yield_model.pkl", "metadata.json"]:
    size_mb = os.path.getsize(f"models/{name}") / 1024 / 1024
    print(f"models/{name}: {size_mb:.2f} MB")
