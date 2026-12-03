"""Text helpers shared by training and serving.

The same normalisation has to run in both places, otherwise the model sees
different text at serving time than it saw in training (training/serving skew).

normalize_text() returns lowercase ASCII words separated by single spaces. Doing
the tokenisation here, instead of inside the model, matters for two reasons that
were found the hard way while building this project:

  * the ONNX StringNormalizer op needs an en_US.UTF-8 locale, which slim Docker
    images do not have, so lowercasing cannot live in the ONNX graph;
  * scikit-learn drops one-letter tokens before building bigrams but the ONNX
    tokenizer keeps them, which made bigram features (and predictions) differ.

With pre-tokenised input both runtimes see exactly the same tokens.
"""
from __future__ import annotations

import re
import unicodedata

_HTML = re.compile(r"<[^>]+>")
# Same default pattern scikit-learn's TfidfVectorizer uses (2+ word characters).
TOKEN_RE = re.compile(r"(?u)\b\w\w+\b")


def normalize_text(value: object) -> str:
    text = "" if value is None else str(value)
    text = _HTML.sub(" ", text)
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")  # cafe, not café
    return " ".join(TOKEN_RE.findall(text.lower()))


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())
