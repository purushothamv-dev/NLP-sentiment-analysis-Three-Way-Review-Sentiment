"""Central configuration for the sentiment pipeline."    ""

from dataclasses import dataclass
from pathlib import Path

LABELS = ("negative", "neutral", "positive")


@dataclass(frozen=True)
class Config:
    text_column: str = "text"
    label_column: str = "label"
    test_size: float = 0.2
    cv_folds: int = 5
    random_state: int = 42
    max_word_features: int = 30000
    max_char_features: int = 50000
    artifacts_dir: Path = Path("artifacts")
