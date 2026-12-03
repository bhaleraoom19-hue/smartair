"""
SmartAir ML Model Trainer (FINAL WORKING VERSION)
"""

import os, json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
from datetime import datetime

MODEL_PATH   = "models/aqi_model.pkl"
DATA_PATH    = "data/realtime_log.csv"
SYNTH_PATH   = "data/synthetic_dataset.csv"
META_PATH    = "models/model_meta.json"

FEATURES = ["mq2", "mq135", "temperature", "humidity",
            "mq2_roll3", "mq135_roll3", "aqi_lag1", "aqi_lag2", "hour_sin", "hour_cos"]


# ---------------- AQI ----------------
def calc_aqi(mq2, mq135):
    raw = (mq2 * 0.4 + mq135 * 0.6) / 4095 * 500
    return float(np.clip(raw, 0, 500))


def aqi_label(aqi):
    if aqi < 51:  return "Good"
    if aqi < 101: return "Moderate"
    if aqi < 151: return "Sensitive"
    if aqi < 201: return "Unhealthy"
    if aqi < 301: return "Very Unhealthy"
    return "Hazardous"


# ---------------- SYNTH DATA ----------------
def generate_synthetic_dataset(n=5000):
    np.random.seed(42)

    hours = np.linspace(0, 24 * (n // 24), n)
    hour_of_day = hours % 24

    mq2   = 800 + 400 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 80, n)
    mq135 = 1200 + 600 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 120, n)
    temp  = 22 + 8 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 1.5, n)
    hum   = 55 + 20 * np.sin(2 * np.pi * hour_of_day / 24) + np.random.normal(0, 5, n)

    mq2   = np.clip(mq2, 0, 4095)
    mq135 = np.clip(mq135, 0, 4095)

    aqi = np.array([calc_aqi(m2, m135) for m2, m135 in zip(mq2, mq135)])
    aqi_future = np.roll(aqi, -450)
    aqi_future[-450:] = aqi[-450:]

    df = pd.DataFrame({
        "timestamp": [datetime.now().isoformat()] * n,
        "mq2": mq2.astype(int),
        "mq135": mq135.astype(int),
        "temperature": np.round(temp, 1),
        "humidity": np.round(hum, 1),
        "aqi": np.round(aqi, 1),
        "aqi_future_30m": np.round(aqi_future, 1),
        "hour": hour_of_day
    })

    os.makedirs("data", exist_ok=True)
    df.to_csv(SYNTH_PATH, index=False)
    return df


# ---------------- FEATURE ENGINEERING ----------------
def engineer_features(df):
    df = df.copy().reset_index(drop=True)

    df["mq2_roll3"]   = df["mq2"].rolling(3, min_periods=1).mean()
    df["mq135_roll3"] = df["mq135"].rolling(3, min_periods=1).mean()
    df["aqi_lag1"]    = df["aqi"].shift(1).fillna(df["aqi"])
    df["aqi_lag2"]    = df["aqi"].shift(2).fillna(df["aqi"])

    hour = df.get("hour", pd.Series(np.zeros(len(df))))
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    return df


# ---------------- SAFE CSV ----------------
def safe_read_csv(path):
    try:
        return pd.read_csv(path, on_bad_lines='skip')
    except:
        return pd.DataFrame()


def clean_dataframe(df):
    cols = ["mq2", "mq135", "temperature", "humidity"]

    for c in cols:
        if c not in df.columns:
            df[c] = 0

    for c in cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    df.dropna(subset=cols, inplace=True)
    return df


# ---------------- TRAIN ----------------
def train(df, source="data"):
    df = engineer_features(df)
    df.dropna(inplace=True)

    X = df[FEATURES].values
    y = df["aqi_future_30m"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train)
    X_te = scaler.transform(X_test)

    gbr = GradientBoostingRegressor(n_estimators=200)
    rf  = RandomForestRegressor(n_estimators=150)

    ridge = Pipeline([
        ("poly", PolynomialFeatures(2, include_bias=False)),
        ("scaler", StandardScaler()),
        ("reg", Ridge(alpha=10))
    ])

    gbr.fit(X_tr, y_train)
    rf.fit(X_tr, y_train)
    ridge.fit(X_tr, y_train)

    def ensemble(X):
        return np.clip(
            0.45*gbr.predict(X) +
            0.40*rf.predict(X) +
            0.15*ridge.predict(X), 0, 500
        )

    y_pred = ensemble(X_te)

    meta = {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
        "rows": len(df),
        "source": source,
        "time": datetime.now().isoformat()
    }

    os.makedirs("models", exist_ok=True)
    joblib.dump({
        "gbr": gbr,
        "rf": rf,
        "ridge": ridge,
        "scaler": scaler
    }, MODEL_PATH)

    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print("✅ Training Done:", meta)
    return meta


# ---------------- PREDICT ----------------
def load_and_predict(mq2, mq135, temp, hum, history):
    if not os.path.exists(MODEL_PATH):
        return calc_aqi(mq2, mq135)

    model = joblib.load(MODEL_PATH)
    scaler = model["scaler"]

    h = history if history else [calc_aqi(mq2, mq135)]

    lag1 = h[-1]
    lag2 = h[-2] if len(h) > 1 else lag1
    roll3 = np.mean(h[-3:])

    hour = datetime.now().hour

    # FIXED feature mapping
    mq2_roll3 = roll3
    mq135_roll3 = roll3

    feat = np.array([[mq2, mq135, temp, hum,
                      mq2_roll3, mq135_roll3,
                      lag1, lag2,
                      np.sin(2*np.pi*hour/24),
                      np.cos(2*np.pi*hour/24)]])

    X = scaler.transform(feat)

    pred = (
        0.45*model["gbr"].predict(X)[0] +
        0.40*model["rf"].predict(X)[0] +
        0.15*model["ridge"].predict(X)[0]
    )

    return float(np.clip(pred, 0, 500))


# ---------------- RUN ----------------
def run():
    if os.path.exists(DATA_PATH) and os.path.getsize(DATA_PATH) > 200:
        print("🔄 Training on real data...")

        df = safe_read_csv(DATA_PATH)
        df = clean_dataframe(df)

        if len(df) < 50:
            print("⚠️ Not enough data → adding synthetic")
            synth = generate_synthetic_dataset(2000)
            df = pd.concat([synth, df])

        if "aqi" not in df.columns:
            df["aqi"] = df.apply(lambda r: calc_aqi(r["mq2"], r["mq135"]), axis=1)

        if "aqi_future_30m" not in df.columns:
            df["aqi_future_30m"] = df["aqi"].shift(-450).fillna(df["aqi"])

        if "hour" not in df.columns:
            df["hour"] = pd.to_datetime(
                df.get("timestamp", ""), errors='coerce'
            ).dt.hour.fillna(0)

        train(df, "real")

    else:
        print("🚀 Using synthetic data...")
        df = generate_synthetic_dataset()
        train(df, "synthetic")


if __name__ == "__main__":
    run()
