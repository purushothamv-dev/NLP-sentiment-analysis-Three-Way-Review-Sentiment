import json
from dataclasses import replace

import pandas as pd
import pytest

from sentiment.cli import main
from sentiment.config import LABELS, Config
from sentiment.data import generate_synthetic_reviews, load_dataset
from sentiment.predict import predict_texts
from sentiment.preprocess import clean_text, tokenize_with_negation
from sentiment.train import train_and_save


@pytest.fixture
def small_cfg(tmp_path):
    return replace(Config(), cv_folds=3, artifacts_dir=tmp_path / "artifacts")


def test_clean_text_replaces_urls_and_lowercases():
    assert clean_text("See HTTPS://example.com   NOW") == "see url now"


def test_negation_marks_following_word():
    tokens = tokenize_with_negation("The food was not good.")
    assert "NOT_good" in tokens
    assert "good" not in tokens


def test_negation_scope_ends_at_punctuation():
    tokens = tokenize_with_negation("Not bad. Great service")
    assert "NOT_bad" in tokens
    assert "great" in tokens
    assert "NOT_great" not in tokens


def test_negation_scope_ends_at_but():
    tokens = tokenize_with_negation("not cheap but excellent")
    assert "NOT_cheap" in tokens
    assert "excellent" in tokens


def test_generate_is_reproducible_and_labelled():
    a = generate_synthetic_reviews(300, seed=5)
    b = generate_synthetic_reviews(300, seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert set(a["label"]) <= set(LABELS)
    assert a["text"].str.len().min() > 0


def test_load_dataset_rejects_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["hi"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="label"):
        load_dataset(path, Config())


def test_load_dataset_rejects_unknown_label(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"text": ["hi"], "label": ["ecstatic"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Unknown labels"):
        load_dataset(path, Config())


def test_train_and_predict_end_to_end(tmp_path, small_cfg):
    df = generate_synthetic_reviews(900, seed=3)
    summary = train_and_save(df, small_cfg)

    assert summary["best_model"] in {"logistic_regression_c1", "logistic_regression_c4", "complement_nb"}
    assert summary["test"]["macro_f1"] > 0.5

    artifacts = small_cfg.artifacts_dir
    for name in ("model.joblib", "metrics.json", "top_terms.json", "errors.csv", "confusion_matrix.png"):
        assert (artifacts / name).exists(), name
    saved = json.loads((artifacts / "metrics.json").read_text())
    assert saved["best_model"] == summary["best_model"]

    from sentiment.predict import load_model

    model = load_model(artifacts / "model.joblib")
    result = predict_texts(
        model,
        [
            "The service was excellent and the staff were friendly.",
            "Terrible product, broke after one day.",
        ],
    )
    assert len(result) == 2
    assert set(result["predicted_label"]) <= set(LABELS)
    prob_cols = [c for c in result.columns if c.startswith("p_")]
    assert result[prob_cols].sum(axis=1).round(2).eq(1.0).all()


def test_cli_generate_then_train(tmp_path):
    data = tmp_path / "reviews.csv"
    assert main(["generate-data", "--rows", "400", "--out", str(data)]) == 0
    assert main(["train", "--data", str(data), "--artifacts", str(tmp_path / "art"), "--cv-folds", "3"]) == 0
    assert (tmp_path / "art" / "model.joblib").exists()
