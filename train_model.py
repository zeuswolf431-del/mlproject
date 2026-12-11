"""
Train Random Forest model for weather max temperature prediction.
Run this script to regenerate the model and dataset.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import joblib

np.random.seed(42)
n_samples = 2000

# Generate synthetic weather data
data = {
    "humidity": np.random.uniform(30, 100, n_samples),
    "pressure": np.random.uniform(980, 1040, n_samples),
    "wind_speed": np.random.uniform(0, 40, n_samples),
    "cloud_cover": np.random.uniform(0, 8, n_samples),
    "temp_min": np.random.uniform(-5, 25, n_samples),
    "precipitation": np.random.exponential(2, n_samples).clip(0, 50),
}

df = pd.DataFrame(data)

# Realistic relationship for temp_max
df["temp_max"] = (
    0.6 * df["temp_min"]
    + 15
    - 0.08 * df["humidity"]
    + 0.05 * (df["pressure"] - 1013)
    - 0.3 * df["cloud_cover"]
    - 0.1 * df["precipitation"]
    + 0.05 * df["wind_speed"]
    + np.random.normal(0, 2.5, n_samples)
).clip(-10, 45)

df.to_csv("weather_data.csv", index=False)
print(f"Dataset saved: weather_data.csv ({df.shape[0]} rows)")

X = df[["humidity", "pressure", "wind_speed", "cloud_cover", "temp_min", "precipitation"]]
y = df["temp_max"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
mae = mean_absolute_error(y_test, preds)
rmse = np.sqrt(mean_squared_error(y_test, preds))
r2 = r2_score(y_test, preds)

print(f"MAE  : {mae:.3f} °C")
print(f"RMSE : {rmse:.3f} °C")
print(f"R²   : {r2:.3f}")

joblib.dump(model, "weather_rf_model.joblib")
print("Model saved: weather_rf_model.joblib")

# Feature importance
imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nFeature Importances:")
print(imp.round(4))
