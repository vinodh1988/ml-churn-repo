from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"


if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    raise FileNotFoundError(
        "Model artifacts not found. Run train_churn_models.py before starting the Flask app."
    )


MODEL = joblib.load(MODEL_PATH)
with METADATA_PATH.open("r", encoding="utf-8") as f:
    METADATA = json.load(f)


app = Flask(__name__)


def _to_model_dataframe(payload: dict) -> pd.DataFrame:
    schema = METADATA["feature_schema"]
    feature_columns = METADATA["feature_columns"]

    row: dict[str, object] = {}
    for feature in feature_columns:
        feature_meta = schema[feature]

        if feature in payload and payload[feature] not in [None, ""]:
            value = payload[feature]
        else:
            value = feature_meta["default"]

        if feature_meta["type"] == "number":
            row[feature] = float(value)
        else:
            row[feature] = str(value)

    return pd.DataFrame([row], columns=feature_columns)


def _predict(payload: dict) -> tuple[float, int]:
    model_input = _to_model_dataframe(payload)
    probability = float(MODEL.predict_proba(model_input)[0, 1])
    prediction = int(probability >= 0.5)
    return probability, prediction


def _probability_plot_png(probability: float) -> bytes:
    non_churn_prob = max(0.0, 1.0 - probability)
    churn_prob = probability

    fig, ax = plt.subplots(figsize=(5, 3.2))
    bars = ax.bar(["Non-Churn", "Churn"], [non_churn_prob, churn_prob])
    bars[0].set_color("#16a34a")
    bars[1].set_color("#dc2626")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title("Prediction Probabilities")

    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.02, f"{height:.2f}", ha="center", va="bottom")

    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", dpi=150)
    plt.close(fig)
    buffer.seek(0)
    return buffer.read()


@app.get("/")
def home():
    return render_template(
        "index.html",
        feature_schema=METADATA["feature_schema"],
        best_model=METADATA["best_model"],
        roc_auc=METADATA["best_model_roc_auc"],
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": METADATA["best_model"]})


@app.post("/api/predict")
def api_predict():
    payload = request.get_json(silent=True) or {}
    probability, prediction = _predict(payload)

    plot_bytes = _probability_plot_png(probability)
    plot_base64 = base64.b64encode(plot_bytes).decode("utf-8")

    return jsonify(
        {
            "prediction": prediction,
            "label": "churn" if prediction == 1 else "non-churn",
            "churn_probability": probability,
            "threshold": 0.5,
            "plot_base64": plot_base64,
        }
    )


@app.post("/api/predict-plot")
def api_predict_plot():
    payload = request.get_json(silent=True) or {}
    probability, _ = _predict(payload)
    plot_bytes = _probability_plot_png(probability)
    return send_file(io.BytesIO(plot_bytes), mimetype="image/png")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
