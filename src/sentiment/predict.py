"""Scoring raw text or CSV files with a saved model.""       "

from pathlib import Path

import joblib
import pandas as pd

from .config import Config


def load_model(model_path):
    return joblib.load(model_path)


def predict_texts(model, texts) -> pd.DataFrame:
    """Predicted label, confidence and per-class probabilities for each text."""
    texts = [str(t) for t in texts]
    proba = model.predict_proba(texts)
    classes = list(model.classes_)
    result = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])
    result.insert(0, "text", texts)
    result.insert(1, "predicted_label", [classes[i] for i in proba.argmax(axis=1)])
    result.insert(2, "confidence", proba.max(axis=1).round(4))
    result[[f"p_{c}" for c in classes]] = result[[f"p_{c}" for c in classes]].round(4)
    return result


def predict_csv(model_path, input_path, output_path, cfg=None) -> pd.DataFrame:
    cfg = cfg or Config()
    model = load_model(model_path)
    df = pd.read_csv(input_path)
    if cfg.text_column not in df.columns:
        raise ValueError(f"Input CSV needs a '{cfg.text_column}' column")
    result = predict_texts(model, df[cfg.text_column].fillna("").tolist())
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result
