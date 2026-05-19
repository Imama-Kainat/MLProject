from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load("model.pkl")

@app.route("/")
def home():
    return {"message": "Backend running"}

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json["data"]
    data = np.array([data])

    prediction = model.predict(data)

    return jsonify({
        "prediction": int(prediction[0])
    })

if __name__ == "__main__":
    app.run(debug=True)