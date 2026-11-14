"""Temporary baseline classifier so the application runs end to end today.

It uses VADER (Hutto & Gilbert, 2014) with the usual compound thresholds
(>= 0.05 positive, <= -0.05 negative). VADER is English-only, so Spanish
comments mostly come out neutral: that weakness is expected and is one of
the reasons Bibidh compares it with TF-IDF classifiers and XLM-T.

As soon as src/model.py exists, pipeline.py uses it instead of this file.
"""

from __future__ import annotations

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

NAME = "VADER baseline (temporary)"
_analyzer: SentimentIntensityAnalyzer | None = None


def _label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def predict(texts: list[str]) -> list[str]:
    global _analyzer
    if _analyzer is None:
        _analyzer = SentimentIntensityAnalyzer()
    return [_label(_analyzer.polarity_scores(t or "")["compound"]) for t in texts]
