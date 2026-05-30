"""
app.py  —  Flask REST API for House Price Predictor
Run:  python backend/app.py
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(BASE_DIR, "models")
FRONTEND    = os.path.join(BASE_DIR, "frontend")

app = Flask(__name__, static_folder=FRONTEND)
CORS(app)

# ── Load artefacts ───────────────────────────────────────────────────────────
try:
    model          = joblib.load(os.path.join(MODELS_DIR, "rf_model.pkl"))
    scaler         = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    feature_cols   = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    locations      = joblib.load(os.path.join(MODELS_DIR, "locations.pkl"))
    model_results  = joblib.load(os.path.join(MODELS_DIR, "model_results.pkl"))
    feat_imp       = joblib.load(os.path.join(MODELS_DIR, "feature_importance.pkl"))
    print("✓ Model artefacts loaded")
except Exception as e:
    print(f"✗ Could not load model: {e}")
    print("  Run: python backend/train_model.py  first")
    sys.exit(1)

NUM_COLS = ["sqft", "bedrooms", "bathrooms", "balconies", "age_years", "floor"]


# ── API Routes ───────────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Validate required fields
        required = ["location", "sqft", "bedrooms", "bathrooms", "balconies",
                    "age_years", "floor"]
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        sqft      = float(data["sqft"])
        bedrooms  = int(data["bedrooms"])
        bathrooms = int(data["bathrooms"])
        balconies = int(data["balconies"])
        age_years = int(data["age_years"])
        floor     = int(data["floor"])
        location  = str(data["location"])

        if location not in locations:
            return jsonify({"error": f"Unknown location: {location}"}), 400

        # Build feature row
        row = {col: 0 for col in feature_cols}
        row.update({
            "sqft":      sqft,
            "bedrooms":  bedrooms,
            "bathrooms": bathrooms,
            "balconies": balconies,
            "age_years": age_years,
            "floor":     floor,
        })
        loc_key = f"loc_{location}"
        if loc_key in row:
            row[loc_key] = 1

        X = pd.DataFrame([row])[feature_cols]
        X[NUM_COLS] = scaler.transform(X[NUM_COLS])

        price        = float(model.predict(X)[0])
        price_low    = price * 0.92
        price_high   = price * 1.08
        price_per_sf = price / sqft

        return jsonify({
            "predicted_price":     round(price, -3),
            "price_low":           round(price_low, -3),
            "price_high":          round(price_high, -3),
            "price_per_sqft":      round(price_per_sf, 1),
            "location":            location,
            "inputs": {
                "sqft": sqft, "bedrooms": bedrooms,
                "bathrooms": bathrooms, "balconies": balconies,
                "age_years": age_years, "floor": floor
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/locations", methods=["GET"])
def get_locations():
    return jsonify({"locations": sorted(locations)})


@app.route("/api/model-info", methods=["GET"])
def model_info():
    return jsonify({
        "model":              "Random Forest Regressor",
        "n_estimators":       150,
        "max_depth":          12,
        "training_samples":   4000,
        "model_comparison":   model_results,
        "top_features":       feat_imp,
    })


# ── Serve frontend ───────────────────────────────────────────────────────────
@app.route("/")
def index():
    return send_from_directory(FRONTEND, "index.html")

@app.route("/<path:path>")
def static_files(path):
    return send_from_directory(FRONTEND, path)


if __name__ == "__main__":
    print(f"\n🏠  House Price Predictor API")
    print(f"    Open → http://localhost:5000\n")
    app.run(debug=True, port=5000)
