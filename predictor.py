import json
from pathlib import Path

import joblib
import pandas as pd

from feature_extraction import FEATURE_NAMES, extract_features

MODELS = Path(__file__).parent / "models"


def predict_url(url):
    url = str(url).strip()
    if not url:
        raise ValueError("Please enter a URL.")

    if not (MODELS / "best_model.joblib").exists():
        raise FileNotFoundError("Models not trained. Run: python train_models.py")

    with open(MODELS / "metadata.json") as f:
        model_name = json.load(f)["best_model"]
    model = joblib.load(MODELS / "best_model.joblib")

    features = extract_features(url)
    frame = pd.DataFrame([[features[n] for n in FEATURE_NAMES]], columns=FEATURE_NAMES)
    probability = float(model.predict_proba(frame)[0][1])

    reasons = []
    if features["has_ip_address"]:
        reasons.append("IP address used as host")
    if not features["uses_https"]:
        reasons.append("No HTTPS")
    if features["suspicious_keywords"]:
        reasons.append("Suspicious keyword in URL")
    if features["has_at_symbol"]:
        reasons.append("@ symbol in URL")
    if features["url_encoding"]:
        reasons.append("URL encoding used")
    if features["url_length"] > 75:
        reasons.append("Long URL")

    return {
        "url": url,
        "model": model_name,
        "prediction": "Phishing" if probability >= 0.5 else "Legitimate",
        "phishing_probability": round(probability * 100, 1),
        "reasons": reasons,
        "features": features,
    }


if __name__ == "__main__":
    print(json.dumps(predict_url(input("Paste URL: ")), indent=2))