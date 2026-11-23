"""Final sentiment model (Bibidh's stage): XLM-T, zero-shot.

train_models.py compared VADER, Naive Bayes, Logistic Regression, SVM and KNN
(TF-IDF / Bag of Words, trained on silver labels) with XLM-T on the 800
human-reviewed comments. XLM-T had the highest macro F1 (0.78), so the
application uses it. It reads the original text, emojis included, because it
was trained on tweets; the cleaned text is only for the classical models.

Needs: pip install -r requirements-models.txt
"""

from __future__ import annotations

NAME = "XLM-T (cardiffnlp/twitter-xlm-roberta-base-sentiment)"
RAW_INPUT = True
_clf = None


def predict(texts: list[str]) -> list[str]:
    global _clf
    if _clf is None:
        from prelabel import load_classifier
        _clf = load_classifier()
    out = []
    for scores in _clf([str(t)[:2000] for t in texts], batch_size=32):
        s = {d["label"].lower(): d["score"] for d in scores}
        out.append(max(s, key=s.get))
    return out
