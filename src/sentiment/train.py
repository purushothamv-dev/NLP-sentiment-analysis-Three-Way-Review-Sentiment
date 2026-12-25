""  "Candidate comparison, final training and artifact saving."""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .config import Config
from .evaluate import evaluate, save_confusion_plot, save_errors, top_terms
from .model import build_candidates, build_pipeline


def train_and_save(df: pd.DataFrame, cfg: Config) -> dict:
    """Cross-validate each candidate on macro F1, refit the best on the training
    split, evaluate on the held-out test split and save artifacts."""
    X = df[cfg.text_column]
    y = df[cfg.label_column]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=cfg.test_size, stratify=y, random_state=cfg.random_state
    )
    cv = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.random_state)

    candidates = {}
    best_name, best_mean, best_pipe = None, -1.0, None
    for name, estimator in build_candidates().items():
        pipe = build_pipeline(estimator, cfg)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        candidates[name] = {
            "cv_macro_f1_mean": round(float(scores.mean()), 4),
            "cv_macro_f1_std": round(float(scores.std()), 4),
        }
        if scores.mean() > best_mean:
            best_name, best_mean, best_pipe = name, float(scores.mean()), pipe

    best_pipe.fit(X_train, y_train)
    test_metrics = evaluate(best_pipe, X_test, y_test)

    out_dir = Path(cfg.artifacts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out_dir / "model.joblib")
    save_confusion_plot(best_pipe, X_test, y_test, out_dir)
    save_errors(best_pipe, X_test, y_test, out_dir)
    (out_dir / "top_terms.json").write_text(json.dumps(top_terms(best_pipe), indent=2))

    summary = {
        "best_model": best_name,
        "candidates": candidates,
        "test": test_metrics,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary
