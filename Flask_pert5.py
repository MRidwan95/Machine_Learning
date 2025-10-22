from flask import Flask, jsonify
import joblib, pandas as pd

app = Flask(__name__)
MODEL = joblib.load("model.pkl")

@app.route("/")
def home():
    return "API is running! Go to /predict to see prediction result."

@app.route("/predict", methods=["GET"])
def predict():
    # Data contoh
    data = {
        "IPK": 3.2,
        "Waktu_Belajar_Jam": 6,
        "Jumlah_Absensi": 12,
        "Rasio_Absensi": 0.90,
        "IPK_x_Study": 19.2
    }

    X = pd.DataFrame([data])
    yhat = MODEL.predict(X)[0]

    # probabilitas predict_proba
    proba = None
    if hasattr(MODEL, "predict_proba"):
        proba = float(MODEL.predict_proba(X)[:, 1][0])

    return jsonify({"prediction": int(yhat), "proba": proba})

if __name__ == "__main__":
    app.run(port=5000, debug=True)
