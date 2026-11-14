"""Model-assisted annotation: XLM-T suggests a sentiment for every comment.

    python prelabel.py          -> data/xlmt_labels.csv

XLM-T (Barbieri et al., 2022; cardiffnlp/twitter-xlm-roberta-base-sentiment) is a
multilingual model trained on tweets in eight languages, used here zero-shot.
Its output has two uses, and only two:

1. SUGGESTION for the hand-labelling sheets. The person still reads every
   comment and confirms or changes the label; the human label is the truth the
   models are evaluated against. The calibration sheet gets no suggestion, so
   it measures agreement between people without the model's influence.
2. SILVER LABELS (weak supervision) to train the classical classifiers of
   Lab 7 on the whole dataset. They are never used to evaluate.

Needs the heavier model packages: pip install -r requirements-models.txt
(about 15 minutes on a 2-CPU GitHub runner for 8,000 comments).
"""

from __future__ import annotations

import time

import pandas as pd

from src import config

MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
OUT = config.DATA_DIR / "xlmt_labels.csv"
BATCH = 32
MAX_TOKENS = 128   # YouTube comments are short; longer ones are truncated


def load_classifier():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model=MODEL, tokenizer=MODEL, top_k=None,
                    truncation=True, max_length=MAX_TOKENS, device=-1)


def label_texts(texts: list[str], classify) -> pd.DataFrame:
    """Run `classify` (a transformers pipeline or a stand-in with the same
    output) and return label, confidence and the three class scores."""
    rows = []
    for i in range(0, len(texts), BATCH):
        for scores in classify(texts[i:i + BATCH], batch_size=BATCH):
            s = {d["label"].lower(): d["score"] for d in scores}
            label = max(s, key=s.get)
            rows.append({"xlmt_label": label, "xlmt_confidence": round(s[label], 3),
                         "xlmt_positive": round(s.get("positive", 0), 3),
                         "xlmt_neutral": round(s.get("neutral", 0), 3),
                         "xlmt_negative": round(s.get("negative", 0), 3)})
        if i and i % (BATCH * 20) == 0:
            print(f"  {i:,} / {len(texts):,}")
    return pd.DataFrame(rows)


def main(classify=None) -> pd.DataFrame:
    df = pd.read_csv(config.RAW_COMMENTS_CSV)
    if "is_creator" in df:
        df = df[~df.is_creator.astype(bool)]
    texts = df.text.fillna("").astype(str).str.slice(0, 2000).tolist()
    t0 = time.time()
    classify = classify or load_classifier()
    out = label_texts(texts, classify)
    out.insert(0, "comment_id", df.comment_id.values)
    out.insert(1, "market", df.market.values)
    config.DATA_DIR.mkdir(exist_ok=True)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Labelled {len(out):,} comments in {time.time() - t0:,.0f} s -> {OUT}")
    print(pd.crosstab(out.market, out.xlmt_label, normalize="index").round(2).to_string())
    return out


if __name__ == "__main__":
    main()
