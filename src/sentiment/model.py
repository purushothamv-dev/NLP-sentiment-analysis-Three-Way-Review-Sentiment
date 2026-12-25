"""Feature extraction and candidate classifiers."  ""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline

from .config import Config
from .preprocess import clean_text, tokenize_with_negation


def build_features(cfg: Config) -> FeatureUnion:
    """Word uni/bigrams (with negation) plus character n-grams, both TF-IDF weighted."""
    word = TfidfVectorizer(
        tokenizer=tokenize_with_negation,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=2,
        max_features=cfg.max_word_features,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        preprocessor=clean_text,
        ngram_range=(2, 5),
        min_df=2,
        max_features=cfg.max_char_features,
        sublinear_tf=True,
    )
    return FeatureUnion([("word", word), ("char", char)])


def build_candidates() -> dict:
    """Estimators compared with cross-validation."""
    return {
        "logistic_regression_c1": LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
        "logistic_regression_c4": LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced"),
        "complement_nb": ComplementNB(alpha=0.5),
    }


def build_pipeline(estimator, cfg: Config) -> Pipeline:
    return Pipeline([("features", build_features(cfg)), ("model", estimator)])
