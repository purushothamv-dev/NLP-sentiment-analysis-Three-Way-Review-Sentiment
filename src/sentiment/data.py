"""Dataset loading, validation and synthetic review generation.""    "

from pathlib import Path

import numpy as np
import pandas as pd

from .config import LABELS, Config

ASPECTS = [
    "the food", "the service", "the staff", "the room", "the price",
    "the delivery", "the app", "the battery", "the support team", "the packaging",
    "the checkout", "the quality",
]
PHRASES = {
    "positive": [
        "was excellent", "really impressed me", "exceeded my expectations",
        "was fast and friendly", "is great value", "works perfectly",
        "made my day", "was outstanding", "was not bad at all", "was not disappointing",
    ],
    "negative": [
        "was terrible", "disappointed me badly", "was slow and rude", "is overpriced",
        "broke after one day", "was a complete waste", "never arrived on time",
        "was awful", "was not good", "did not work", "was not worth the money",
    ],
    "neutral": [
        "was okay", "was average", "is what I expected", "was fine I guess",
        "did the job", "was neither good nor bad", "was alright",
    ],
}
OPENERS = ["", "", "Honestly, ", "Frankly, ", "Overall, ", "To be fair, "]
CLOSERS = ["", "", " Thanks.", " Just my opinion.", " Anyway."]
LABEL_NOISE = 0.05


def _capitalize(s: str) -> str:
    return s[:1].upper() + s[1:]


def generate_synthetic_reviews(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Create short English reviews with a three-way sentiment label.

    About 5% of labels are flipped so the task is not trivially separable.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(LABELS, size=n_rows, p=[0.35, 0.20, 0.45])

    texts = []
    for label in labels:
        n_clauses = int(rng.integers(1, 3))
        clauses = [
            f"{rng.choice(ASPECTS)} {rng.choice(PHRASES[label])}" for _ in range(n_clauses)
        ]
        text = str(rng.choice(OPENERS)) + clauses[0] + "."
        for extra in clauses[1:]:
            text += " " + _capitalize(extra) + "."
        text += str(rng.choice(CLOSERS))
        texts.append(text)

    final_labels = []
    flips = rng.random(n_rows) < LABEL_NOISE
    for label, flip in zip(labels, flips):
        label = str(label)
        if flip:
            label = str(rng.choice([x for x in LABELS if x != label]))
        final_labels.append(label)

    return pd.DataFrame(
        {
            "review_id": [f"R{i:06d}" for i in range(1, n_rows + 1)],
            "text": texts,
            "label": final_labels,
        }
    )


def load_dataset(path: Path, cfg: Config) -> pd.DataFrame:
    """Read a CSV with text and label columns, clean it and validate the labels."""
    df = pd.read_csv(path)
    missing = [c for c in (cfg.text_column, cfg.label_column) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.dropna(subset=[cfg.text_column, cfg.label_column]).copy()
    df[cfg.text_column] = df[cfg.text_column].astype(str).str.strip()
    df[cfg.label_column] = df[cfg.label_column].astype(str).str.strip().str.lower()
    df = df[df[cfg.text_column] != ""]

    bad = sorted(set(df[cfg.label_column]) - set(LABELS))
    if bad:
        raise ValueError(f"Unknown labels {bad}; expected one of {list(LABELS)}")
    return df.reset_index(drop=True)
