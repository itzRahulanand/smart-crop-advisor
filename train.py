"""Train both models and save them to models/.

Run once:  python train.py
Creates:   models/crop_model.pkl, models/yield_model.pkl, models/metadata.json
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (accuracy_score, mean_absolute_error, median_absolute_error, precision_recall_fscore_support,
                             r2_score, root_mean_squared_error)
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
crop_pred = crop_model.predict(X_test)
crop_accuracy = accuracy_score(y_test, crop_pred)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, crop_pred, average="macro")
print(f"Crop model: accuracy {crop_accuracy:.2%}, precision {precision:.2%}, recall {recall:.2%}, F1 {f1:.2%}")

# The usual range of each reading per crop (middle 80% of its samples), so the app can show why a crop fits
low = crop_df.groupby("label")[CROP_FEATURES].quantile(0.1).round(1)
high = crop_df.groupby("label")[CROP_FEATURES].quantile(0.9).round(1)
crop_ranges = {crop: {f: [float(low.loc[crop, f]), float(high.loc[crop, f])] for f in CROP_FEATURES} for crop in low.index}


def recorded_limits(df, group, columns, digits):
    """Lowest and highest value recorded per group, rounded outwards so no real record falls outside."""
    scale, groups = 10 ** digits, df.groupby(group)[columns]
    low = np.floor((groups.min() * scale).round(6)) / scale
    high = np.ceil((groups.max() * scale).round(6)) / scale
    return {name: {c: [float(low.loc[name, c]), float(high.loc[name, c])] for c in columns} for name in low.index}


# A forest always names some crop, even for impossible conditions, so the API only shows a crop inside these limits
crop_limits = recorded_limits(crop_df, "label", CROP_FEATURES, digits=1)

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
yield_pred = yield_model.predict(X_test)
yield_r2 = r2_score(y_test, yield_pred)
# The source counts coconut in nuts and these fibres in bales, not tonnes. Coconut (thousands of nuts per hectare)
# dominates R2, so score the crops measured in tonnes separately.
UNITS = {"Coconut": "nuts", "Cotton(lint)": "bales", "Jute": "bales", "Mesta": "bales"}
tonnes = ~pd.Series(X_test[:, 0]).isin(UNITS).to_numpy()
yield_r2_tonnes = r2_score(y_test[tonnes], yield_pred[tonnes])
yield_median_error = median_absolute_error(y_test[tonnes], yield_pred[tonnes])
print(f"Yield model R2: {yield_r2:.3f} (crops in tonnes only: {yield_r2_tonnes:.3f}, median error {yield_median_error:.2f} t/ha)")
print(f"  crops in tonnes: MAE {mean_absolute_error(y_test[tonnes], yield_pred[tonnes]):.2f}, "
      f"RMSE {root_mean_squared_error(y_test[tonnes], yield_pred[tonnes]):.2f} t/ha")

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

# Crops really grown in each state and season (3+ records), so the app never ranks a crop the model has not seen there.
# Crops counted in nuts or bales are left out, because their numbers can't be compared with tonnes.
in_tonnes = yield_df[~yield_df["Crop"].isin(UNITS)]
grown = {}
for (state, season, crop), n in in_tonnes.groupby(["State", "Season", "Crop"]).size().items():
    if n >= 3:
        grown.setdefault(state, {}).setdefault(season, []).append(crop)

# Every state each crop was recorded in, so the app can refuse to estimate a crop where it has never been grown
crop_states = {crop: sorted(states.unique()) for crop, states in yield_df.groupby("Crop")["State"]}

# The same limits for harvests. Fertilizer and pesticide are compared per hectare, because the totals depend on the area.
yield_limits = recorded_limits(yield_df.assign(
    area=yield_df["Area"], rainfall=yield_df["Annual_Rainfall"],
    fertilizer=yield_df["Fertilizer"] / yield_df["Area"], pesticide=yield_df["Pesticide"] / yield_df["Area"],
), "Crop", ["area", "rainfall", "fertilizer", "pesticide"], digits=2)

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
    "crop_ranges": crop_ranges,
    "crop_limits": crop_limits,
    "yield_limits": yield_limits,
    "units": UNITS,
    "grown": grown,
    "crop_states": crop_states,
    "scores": {"crop_accuracy": round(crop_accuracy, 4), "yield_r2": round(yield_r2, 4),
               "yield_r2_tonnes": round(yield_r2_tonnes, 4), "yield_median_error": round(yield_median_error, 4)},
    "rows": {"crop": len(crop_df), "yield": len(yield_df)},
}
with open("models/metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)

for name in ["crop_model.pkl", "yield_model.pkl", "metadata.json"]:
    size_mb = os.path.getsize(f"models/{name}") / 1024 / 1024
    print(f"models/{name}: {size_mb:.2f} MB")
