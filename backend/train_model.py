"""
train_model.py
Generates synthetic Bengaluru-style house data, trains a Random Forest
model, and saves the model + artefacts for the Flask API to use.
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error

SEED = 42
np.random.seed(SEED)

# ── 1. Synthetic data ────────────────────────────────────────────────────────
LOCATIONS = {
    "Whitefield":     {"base": 65,  "std": 18},
    "Indiranagar":    {"base": 120, "std": 25},
    "Koramangala":    {"base": 115, "std": 22},
    "HSR Layout":     {"base": 95,  "std": 20},
    "Electronic City":{"base": 55,  "std": 12},
    "Marathahalli":   {"base": 70,  "std": 15},
    "Rajajinagar":    {"base": 100, "std": 20},
    "Hebbal":         {"base": 80,  "std": 18},
    "JP Nagar":       {"base": 90,  "std": 18},
    "Sarjapur Road":  {"base": 72,  "std": 16},
}

N = 5000

loc_names = list(LOCATIONS.keys())
locations = np.random.choice(loc_names, N)
bedrooms  = np.random.choice([1, 2, 3, 4, 5], N, p=[0.10, 0.35, 0.35, 0.15, 0.05])
bathrooms = np.clip(bedrooms + np.random.choice([-1, 0, 1], N, p=[0.1, 0.7, 0.2]), 1, 6)
balconies = np.random.choice([0, 1, 2, 3], N, p=[0.15, 0.45, 0.30, 0.10])
age       = np.random.randint(0, 30, N)
floor     = np.random.randint(0, 25, N)
sqft_base = bedrooms * 550 + np.random.normal(0, 120, N)
sqft      = np.clip(sqft_base, 300, 6000).astype(int)

prices = []
for i in range(N):
    loc  = locations[i]
    ppsf = np.random.normal(LOCATIONS[loc]["base"], LOCATIONS[loc]["std"])
    ppsf = max(ppsf, 20)
    price = (sqft[i] * ppsf
             + bedrooms[i] * 2_00_000
             + bathrooms[i] * 1_00_000
             + balconies[i] * 50_000
             - age[i] * 30_000
             + floor[i] * 20_000
             + np.random.normal(0, 3_00_000))
    prices.append(max(price, 10_00_000))

df = pd.DataFrame({
    "location": locations,
    "sqft":     sqft,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms.astype(int),
    "balconies": balconies,
    "age_years": age,
    "floor":    floor,
    "price":    np.round(prices, -3).astype(int),
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/house_data.csv", index=False)
print(f"Dataset: {df.shape[0]} rows × {df.shape[1]} cols")

# ── 2. Feature engineering ───────────────────────────────────────────────────
df["price_per_sqft"] = df["price"] / df["sqft"]

loc_dummies = pd.get_dummies(df["location"], prefix="loc", drop_first=True)
X = pd.concat([
    df[["sqft","bedrooms","bathrooms","balconies","age_years","floor"]],
    loc_dummies
], axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=SEED
)

scaler = StandardScaler()
num_cols = ["sqft","bedrooms","bathrooms","balconies","age_years","floor"]
X_train_s = X_train.copy()
X_test_s  = X_test.copy()
X_train_s[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test_s[num_cols]  = scaler.transform(X_test[num_cols])

# ── 3. Train & compare models ─────────────────────────────────────────────────
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=10),
    "Decision Tree":     DecisionTreeRegressor(max_depth=8, random_state=SEED),
    "Random Forest":     RandomForestRegressor(
                             n_estimators=150, max_depth=12,
                             random_state=SEED, n_jobs=-1),
}

results = {}
for name, mdl in models.items():
    mdl.fit(X_train_s, y_train)
    preds = mdl.predict(X_test_s)
    results[name] = {
        "MAE":  int(mean_absolute_error(y_test, preds)),
        "RMSE": int(np.sqrt(mean_squared_error(y_test, preds))),
        "R2":   round(r2_score(y_test, preds), 4),
    }
    print(f"{name:22s}  MAE={results[name]['MAE']:>10,}  "
          f"RMSE={results[name]['RMSE']:>10,}  R²={results[name]['R2']}")

# ── 4. Save best model (Random Forest) + artefacts ──────────────────────────
os.makedirs("models", exist_ok=True)

best_model = models["Random Forest"]
joblib.dump(best_model, "models/rf_model.pkl")
joblib.dump(scaler,     "models/scaler.pkl")
joblib.dump(list(X.columns), "models/feature_cols.pkl")
joblib.dump(loc_names,  "models/locations.pkl")
joblib.dump(results,    "models/model_results.pkl")

# Feature importance
fi = pd.Series(best_model.feature_importances_, index=X.columns)
fi_top = fi.nlargest(10).to_dict()
joblib.dump({k: round(float(v), 4) for k, v in fi_top.items()},
            "models/feature_importance.pkl")

print("\nAll artefacts saved to models/")
