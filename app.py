
from flask import Flask, request, jsonify
# import mysql.connector
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# 🔹 Connect to MySQL (XAMPP)
# db = mysql.connector.connect(
#     host="localhost",
#     user="root",
#     password="",
#     database="lettuce_sphere"
# )
# cursor = db.cursor()

# 🔹 Load ML model with joblib
model = joblib.load("random_forest_BN_dataset_V3.pkl")

# 🔹 API: Add sensor data
# @app.route("/add_sensor", methods=["POST"])
# def add_sensor():
#     try:
#         data = request.get_json()
#         ph = float(data["ph"])
#         ec = float(data["ec"])
#         temp = float(data["temperature"])

#         sql = "INSERT INTO sensor_data (ph, ec, temperature) VALUES (%s, %s, %s)"
#         cursor.execute(sql, (ph, ec, temp))
#         db.commit()

#         return jsonify({"status": "success", "message": "Sensor data stored!"})
#     except Exception as e:
#         return jsonify({"status": "error", "message": str(e)})

# 🔹 API: Predict lettuce health
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        ph = float(data["ph"])
        ec = float(data["ec"])
        temp = float(data["temperature"])

        # Format features as 2D array
        features = np.array([[ph, ec, temp]])
        prediction = model.predict(features)[0]  # 0 = Unhealthy, 1 = Healthy

        # Convert numeric to label
        label = "Healthy" if prediction == 1 else "Unhealthy"

        return jsonify({"status": "success", "prediction": label})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
