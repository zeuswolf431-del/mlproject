"""
Weather Prediction Flask App using Random Forest
Predicts Maximum Temperature based on weather features.
"""

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "weather_rf_model.joblib")
model = joblib.load(MODEL_PATH)

# Feature names in the order expected by the model
FEATURE_NAMES = [
    "humidity",
    "pressure",
    "wind_speed",
    "cloud_cover",
    "temp_min",
    "precipitation",
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form data
        data = request.form if request.form else request.get_json()

        humidity = float(data.get("humidity", 50))
        pressure = float(data.get("pressure", 1013))
        wind_speed = float(data.get("wind_speed", 10))
        cloud_cover = float(data.get("cloud_cover", 4))
        temp_min = float(data.get("temp_min", 10))
        precipitation = float(data.get("precipitation", 0))

        # Validate ranges (basic sanity checks)
        if not (0 <= humidity <= 100):
            return jsonify({"error": "Humidity must be between 0 and 100"}), 400
        if not (950 <= pressure <= 1050):
            return jsonify({"error": "Pressure must be between 950 and 1050 hPa"}), 400
        if not (0 <= wind_speed <= 100):
            return jsonify({"error": "Wind speed must be between 0 and 100"}), 400
        if not (0 <= cloud_cover <= 8):
            return jsonify({"error": "Cloud cover must be between 0 and 8 oktas"}), 400
        if not (-20 <= temp_min <= 40):
            return jsonify({"error": "Temp min must be between -20 and 40 °C"}), 400
        if not (0 <= precipitation <= 100):
            return jsonify({"error": "Precipitation must be between 0 and 100 mm"}), 400

        # Prepare features in correct order (DataFrame keeps feature names)
        import pandas as pd
        features = pd.DataFrame(
            [[humidity, pressure, wind_speed, cloud_cover, temp_min, precipitation]],
            columns=FEATURE_NAMES,
        )

        # Predict
        prediction = model.predict(features)[0]
        prediction = round(float(prediction), 2)

        return jsonify(
            {
                "prediction": prediction,
                "unit": "°C",
                "message": f"Predicted Maximum Temperature: {prediction} °C",
                "inputs": {
                    "humidity": humidity,
                    "pressure": pressure,
                    "wind_speed": wind_speed,
                    "cloud_cover": cloud_cover,
                    "temp_min": temp_min,
                    "precipitation": precipitation,
                },
            }
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/health")
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})


if __name__ == "__main__":
    # For local development
    app.run(host="0.0.0.0", port=5000, debug=True)
