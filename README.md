# 🏠 PropSense — House Price Predictor

A full-stack machine learning web application that predicts Bengaluru property
prices using a trained **Random Forest** model, a **Flask** REST API backend,
and a clean, responsive **HTML/CSS/JS** frontend.
(currently using generated data for the project)
---

## Project structure

```
house-price-predictor/
│
├── backend/
│   ├── train_model.py       # Generates data, trains all 4 models, saves artefacts
│   └── app.py               # Flask REST API (serves predictions + frontend)
│
├── frontend/
│   ├── index.html           # Single-page UI
│   └── static/
│       ├── css/style.css    # All styles (DM Serif Display + DM Sans)
│       └── js/main.js       # API calls, counter controls, result rendering
│
├── data/
│   └── house_data.csv       # Generated after running train_model.py
│
├── models/                  # Generated after running train_model.py
│   ├── rf_model.pkl         # Trained Random Forest (best model)
│   ├── scaler.pkl           # StandardScaler fitted on training data
│   ├── feature_cols.pkl     # Ordered list of feature column names
│   ├── locations.pkl        # List of valid location strings
│   ├── model_results.pkl    # MAE / RMSE / R² for all 4 models
│   └── feature_importance.pkl  # Top-10 feature importances
│
├── notebooks/               # (optional) place Jupyter notebooks here
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1 · Install dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2 · Train the model

```bash
python backend/train_model.py
```

This generates `data/house_data.csv` and all `.pkl` artefacts inside `models/`.
You will see a comparison of all four models printed to the terminal:

```
Linear Regression       MAE=   150,xxx  RMSE=   207,xxx  R²=0.45
Ridge Regression        MAE=   150,xxx  RMSE=   207,xxx  R²=0.45
Decision Tree           MAE=   111,xxx  RMSE=   197,xxx  R²=0.50
Random Forest           MAE=   108,xxx  RMSE=   181,xxx  R²=0.58
```

### 3 · Start the API + frontend

```bash
python backend/app.py
```

Open your browser at **http://localhost:5000**.

---

## API reference

| Method | Endpoint            | Description                          |
|--------|---------------------|--------------------------------------|
| POST   | `/api/predict`      | Predict house price from JSON input  |
| GET    | `/api/locations`    | List of all valid neighbourhood names|
| GET    | `/api/model-info`   | Model metadata, comparison, features |

### POST `/api/predict` — example

**Request**
```json
{
  "location":  "Koramangala",
  "sqft":      1400,
  "bedrooms":  3,
  "bathrooms": 2,
  "balconies": 1,
  "age_years": 5,
  "floor":     4
}
```

**Response**
```json
{
  "predicted_price": 14200000,
  "price_low":       13064000,
  "price_high":      15336000,
  "price_per_sqft":  10142.8,
  "location":        "Koramangala",
  "inputs": { "sqft": 1400, "bedrooms": 3, ... }
}
```

---

## ML concepts covered

| Concept | Where it appears |
|---|---|
| Regression vs. Classification | House price is a continuous output → regression |
| Feature engineering | `price_per_sqft`, one-hot encoding of location |
| Train / test split | 80/20, `random_state=42` for reproducibility |
| StandardScaler | Fitted on train only, applied to test |
| Linear Regression | Baseline model |
| Ridge / Lasso | Regularised linear models; `alpha` controls penalty |
| Decision Tree | Non-linear splits; `max_depth` prevents overfitting |
| Random Forest | Ensemble of 150 trees; `n_estimators`, `max_depth` |
| MAE, RMSE, R² | Evaluation metrics compared across all models |
| Feature importance | `feature_importances_` attribute of Random Forest |

---

## Key hyperparameters explained

| Parameter | Model | What it controls |
|---|---|---|
| `alpha` | Ridge / Lasso | Regularisation strength — higher = more shrinkage of coefficients |
| `max_depth` | Decision Tree, Random Forest | Max tree depth — limits model complexity, reduces overfitting |
| `n_estimators` | Random Forest | Number of trees — more = more stable predictions, slower training |
| `max_features` | Random Forest | Features sampled per split — controls diversity between trees |
| `test_size` | All | Fraction of data held out for evaluation |
| `random_state` | All | Seed for reproducibility |

---

## Extending the project

- **Use real data** — download the [Bengaluru House Data](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data) from Kaggle and replace the synthetic generator in `train_model.py`.
- **Add cross-validation** — use `cross_val_score` for more robust R² estimates.
- **Tune hyperparameters** — add `GridSearchCV` around the Random Forest.
- **Log-transform the target** — try `np.log1p(y)` before training and `np.expm1` after predicting; often improves RMSE on skewed price distributions.
- **Deploy** — the app is ready for Railway, Render, or any PaaS that supports Python. Set `debug=False` and add a `Procfile`: `web: python backend/app.py`.

---

## Tech stack

| Layer | Technology |
|---|---|
| ML / data | Python · pandas · NumPy · scikit-learn |
| API | Flask · Flask-CORS · joblib |
| Frontend | HTML5 · CSS3 · Vanilla JavaScript |
| Fonts | DM Serif Display · DM Sans (Google Fonts) |

---

> **Disclaimer:** Prices are model estimates based on synthetic training data and are not real valuations. Do not use for financial decisions.
