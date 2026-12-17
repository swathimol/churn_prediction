"""Train a simple bank fraud detection model on synthetic data and save it."""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

rng = np.random.default_rng(42)
N = 20000

df = pd.DataFrame({
    "amount": rng.exponential(scale=120, size=N).round(2),
    "hour": rng.integers(0, 24, N),
    "distance_from_home_km": rng.exponential(scale=15, size=N).round(1),
    "is_foreign": rng.binomial(1, 0.05, N),
    "txn_last_24h": rng.poisson(2, N),
    "account_age_days": rng.integers(5, 4000, N),
    "is_online": rng.binomial(1, 0.4, N),
})

# Synthetic fraud rule: risky patterns raise fraud probability
risk = (
    0.004 * df["amount"]
    + 0.02 * df["distance_from_home_km"]
    + 1.5 * df["is_foreign"]
    + 0.25 * df["txn_last_24h"]
    + 0.8 * ((df["hour"] <= 4) | (df["hour"] >= 23))
    + 0.5 * df["is_online"]
    - 0.0004 * df["account_age_days"]
)
prob = 1 / (1 + np.exp(-3 * (risk - 3.2)))
df["is_fraud"] = rng.binomial(1, prob)

print("Fraud rate:", df["is_fraud"].mean().round(4))

X = df.drop(columns="is_fraud")
y = df["is_fraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(
    n_estimators=150, max_depth=10, class_weight="balanced",
    random_state=42, n_jobs=-1,
)
model.fit(X_train, y_train)
print(classification_report(y_test, model.predict(X_test)))

joblib.dump({"model": model, "features": list(X.columns)}, "model.pkl", compress=3)
print("Saved model.pkl")
