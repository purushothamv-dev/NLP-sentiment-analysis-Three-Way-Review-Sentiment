""     "Text cleaning and tokenization, including simple negation handling.

"The food was not good." becomes tokens such as "not", "NOT_good", so the model
can tell "good" apart from "not good". Negation scope ends at punctuation or "but".
"""

import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
TOKEN_RE = re.compile(r"[a-z]+(?:'[a-z]+)?|[!?.,;]")
BREAK_TOKENS = {"!", "?", ".", ",", ";", "but"}
NEGATORS = {
    "not", "no", "never", "nor", "none", "nothing", "without", "cannot",
    "don't", "doesn't", "didn't", "isn't", "wasn't", "aren't", "weren't",
    "won't", "can't", "couldn't", "shouldn't", "wouldn't", "hasn't", "haven't",
}


def clean_text(text: str) -> str:
    """Lowercase, replace URLs with a placeholder and collapse whitespace."""
    text = URL_RE.sub(" url ", str(text).lower())
    return " ".join(text.split())


def tokenize_with_negation(text: str) -> list:
    """Split text into tokens and mark words that follow a negator with NOT_."""
    tokens = []
    negating = False
    for tok in TOKEN_RE.findall(clean_text(text)):
        if tok in BREAK_TOKENS:
            negating = False
            if tok != "but":
                tokens.append(tok)
            continue
        if tok in NEGATORS:
            negating = True
            tokens.append(tok)
            continue
        tokens.append(f"NOT_{tok}" if negating else tok)
    return tokens
