"""Application entry point (Sebastian) - glues every member's stage together.

    collect (Sebastian) -> clean (Aakash) -> classify (Bibidh) -> score (Wesley)

Each stage lives in its own module under src/. This file only fixes the
contract between them, so everyone can work in parallel:

    src/preprocess.py  (Aakash)  clean_text(text: str) -> str
                                 preprocess(df: DataFrame) -> DataFrame   adds: clean_text, lang, aspects
    src/model.py       (Bibidh)  predict(texts: list[str]) -> list[str]   "positive" | "negative" | "neutral"
    src/scores.py      (Wesley)  reputation_scores(df: DataFrame) -> DataFrame
                                 plot_all(scores: DataFrame, out_dir: Path) -> None

Until a module exists, the matching stage is skipped with a clear message.

Usage:
    python pipeline.py                      # raw_comments.csv -> scored outputs
    python pipeline.py --text "battery is amazing but the camera is bad"
"""

from __future__ import annotations

import argparse
import importlib

import pandas as pd

from src import config

LABELS = {"positive", "negative", "neutral"}


def _stage(module: str):
    try:
        return importlib.import_module(f"src.{module}")
    except ModuleNotFoundError as e:
        if e.name == f"src.{module}":
            return None
        raise


MAX_CHARS = 5000  # longer input is cut; YouTube comments are at most 10,000 characters


def active_model():
    """Bibidh's model when it exists, otherwise the temporary VADER baseline."""
    return _stage("model") or importlib.import_module("src.baseline")


def classify_detailed(text) -> dict:
    """Feature 3 with the reason behind the answer, for the app and Table 6.

    Any input is accepted: None, numbers, empty strings, only emojis, very long
    text. Input with nothing to judge is reported as neutral, never an error.
    """
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    raw = text.strip()[:MAX_CHARS]
    if not raw:
        return {"label": "neutral", "model": "rule: empty input", "clean_text": ""}

    pre = _stage("preprocess")
    cleaned = (pre.clean_text(raw) if pre else raw) or ""
    if not any(ch.isalpha() for ch in cleaned) and not _has_emoji(cleaned):
        return {"label": "neutral", "model": "rule: no words to judge", "clean_text": cleaned}

    model = active_model()
    label = model.predict([raw if getattr(model, "RAW_INPUT", False) else cleaned])[0]
    if label not in LABELS:
        raise ValueError(f"model returned {label!r}, expected one of {LABELS}")
    return {"label": label, "model": getattr(model, "NAME", model.__name__), "clean_text": cleaned}


def classify(text) -> str:
    """Sentiment of any new comment: 'positive', 'negative' or 'neutral'."""
    return classify_detailed(text)["label"]


def _has_emoji(text: str) -> bool:
    return any(ord(ch) >= 0x2600 for ch in text)


def run_pipeline() -> None:
    df = pd.read_csv(config.RAW_COMMENTS_CSV)
    print(f"Loaded {len(df)} comments")

    pre = _stage("preprocess")
    if pre is None:
        print("Skip: src/preprocess.py not ready (Aakash)")
        return
    df = pre.preprocess(df)
    df.to_csv(config.DATA_DIR / "clean_comments.csv", index=False, encoding="utf-8-sig")

    model = active_model()
    print(f"Classifying with {getattr(model, 'NAME', model.__name__)}")
    col = "text" if getattr(model, "RAW_INPUT", False) else "clean_text"
    df["sentiment"] = model.predict(df[col].fillna("").astype(str).tolist())
    df.to_csv(config.DATA_DIR / "scored_comments.csv", index=False, encoding="utf-8-sig")

    scores_mod = _stage("scores")
    if scores_mod is None:
        print("Skip: src/scores.py not ready (Wesley)")
        return
    out = config.ROOT / "outputs"
    out.mkdir(exist_ok=True)
    scores = scores_mod.reputation_scores(df)
    scores.to_csv(out / "reputation_scores.csv", index=False)
    scores_mod.plot_all(scores, out)
    print(f"Done: see {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", help="classify one comment and exit")
    args = ap.parse_args()
    if args.text is not None:
        print(classify(args.text))
    else:
        run_pipeline()
