"""Metrics, error analysis, top-term explanations and plots.""   "

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .config import LABELS


def evaluate(pipe, X_test, y_test) -> dict:
    """Accuracy, macro F1, per-class report and confusion matrix on the test split."""
    y_pred = pipe.predict(X_test)
    labels = list(LABELS)
    report = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = {
        lab: {k: round(float(v), 4) for k, v in report[lab].items()} for lab in labels
    }
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=labels).tolist(),
    }


def save_errors(pipe, X_test, y_test, out_dir: Path, limit: int = 50) -> Path:
    """Write misclassified test reviews to errors.csv for manual inspection."""
    y_pred = pipe.predict(X_test)
    mask = np.asarray(y_pred) != np.asarray(y_test)
    errors = pd.DataFrame(
        {
            "text": np.asarray(X_test)[mask],
            "true_label": np.asarray(y_test)[mask],
            "predicted_label": np.asarray(y_pred)[mask],
        }
    ).head(limit)
    out_path = Path(out_dir) / "errors.csv"
    errors.to_csv(out_path, index=False)
    return out_path


def top_terms(pipe, n: int = 15) -> dict:
    """The n features most indicative of each class.

    Uses linear coefficients for logistic regression and the feature log
    probabilities for Complement Naive Bayes.
    """
    names = pipe.named_steps["features"].get_feature_names_out()
    model = pipe.named_steps["model"]
    weights = model.coef_ if hasattr(model, "coef_") else model.feature_log_prob_
    result = {}
    for i, cls in enumerate(model.classes_):
        order = np.argsort(weights[i])[::-1][:n]
        result[str(cls)] = [str(names[j]) for j in order]
    return result


def save_confusion_plot(pipe, X_test, y_test, out_dir: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    y_pred = pipe.predict(X_test)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=list(LABELS), ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    out_path = Path(out_dir) / "confusion_matrix.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
