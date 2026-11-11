"""Sentiment scoring with FinBERT only (P2, PHI-172).

FinBERT (``ProsusAI/finbert``) is a BERT model fine-tuned on financial text.
It is the project's only sentiment scorer: VADER, TextBlob and the news
vendor's own score were removed in P2.

The score definition is unchanged from the earlier multi-tool version:

    score = P(positive) - P(negative)

from a softmax over the model's three outputs, one text per call, truncated
to 512 tokens. It runs offline from the local Hugging Face cache. If the
model isn't cached, loading raises ``FinbertNotCachedError`` instead of
quietly returning neutral scores.
"""
import os
import time
from typing import Dict, Iterable, List

import pandas as pd

# Never reach for the network: the model must already be in the local cache.
# Set before transformers is imported, because the hub client reads it then.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

DEFAULT_MODEL = "ProsusAI/finbert"
MAX_TOKENS = 512

# The order the score definition relies on.
_EXPECTED_LABELS = ["positive", "negative", "neutral"]


class FinbertNotCachedError(RuntimeError):
    """FinBERT could not be loaded from the local Hugging Face cache."""


def scores_from_logits(logits) -> List[Dict[str, float]]:
    """Turn model outputs into probabilities and the score.

    ``logits`` is a batch of three numbers per text, in the order
    positive, negative, neutral.
    """
    probabilities = torch.nn.functional.softmax(
        torch.as_tensor(logits, dtype=torch.float32), dim=-1)
    rows = []
    for probs in probabilities.tolist():
        rows.append({
            "positive": probs[0],
            "negative": probs[1],
            "neutral": probs[2],
            "score": probs[0] - probs[1],
        })
    return rows


class SentimentAnalyzer:
    """Scores financial text with FinBERT."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name, local_files_only=True)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_name, local_files_only=True)
        except Exception as error:  # noqa: BLE001 - re-raised with context
            raise FinbertNotCachedError(
                f"Could not load {model_name} from the local Hugging Face "
                f"cache (offline). Original error: {error}"
            ) from error
        self.model.eval()

        labels = [self.model.config.id2label[i].lower() for i in range(3)]
        if labels != _EXPECTED_LABELS:
            raise RuntimeError(
                f"{model_name} label order is {labels}, expected "
                f"{_EXPECTED_LABELS}; the score definition would be wrong.")
        self.model_revision = getattr(self.model.config, "_commit_hash", None)

    def analyze_finbert(self, text: str) -> Dict[str, float]:
        """Score one text. Returns positive, negative, neutral and score."""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=MAX_TOKENS,
            padding=True,
        )
        with torch.no_grad():
            outputs = self.model(**inputs)
        return scores_from_logits(outputs.logits)[0]

    def score_titles(self, titles: Iterable[str], progress_every: int = 2000):
        """Score every title. Each distinct text is run through the model once.

        Returns ``(frame, stats)``. ``frame`` has one row per input title, in
        order, with ``finbert_positive``, ``finbert_negative``,
        ``finbert_neutral`` and ``finbert_score``.
        """
        titles = pd.Series(list(titles), dtype="object").astype(str)
        unique = list(dict.fromkeys(titles))
        started = time.perf_counter()
        cache = {}
        for position, text in enumerate(unique, start=1):
            cache[text] = self.analyze_finbert(text)
            if progress_every and position % progress_every == 0:
                elapsed = time.perf_counter() - started
                print(f"  scored {position}/{len(unique)} distinct titles "
                      f"({position / elapsed:.1f}/s)")
        seconds = time.perf_counter() - started

        frame = pd.DataFrame({
            "finbert_positive": [cache[t]["positive"] for t in titles],
            "finbert_negative": [cache[t]["negative"] for t in titles],
            "finbert_neutral": [cache[t]["neutral"] for t in titles],
            "finbert_score": [cache[t]["score"] for t in titles],
        })
        stats = {
            "titles": int(len(titles)),
            "distinct_titles_scored": int(len(unique)),
            "seconds": round(seconds, 2),
            "distinct_titles_per_second": round(len(unique) / seconds, 2)
            if seconds > 0 else None,
            "model": self.model_name,
            "model_revision": self.model_revision,
            "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
        }
        return frame, stats
