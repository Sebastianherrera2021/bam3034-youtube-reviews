"""prelabel.py with a stand-in for the model (no download needed)."""

import pandas as pd

import prelabel
from src import config


def fake_pipeline(texts, batch_size=32):
    out = []
    for t in texts:
        pos = 0.8 if "good" in t else 0.1
        neg = 0.8 if "bad" in t else 0.1
        out.append([{"label": "Positive", "score": pos}, {"label": "Negative", "score": neg},
                    {"label": "Neutral", "score": 1 - pos - neg if pos + neg < 1 else 0.0}])
    return out


def test_prelabel_writes_one_label_per_customer_comment(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "RAW_COMMENTS_CSV", tmp_path / "raw.csv")
    monkeypatch.setattr(prelabel, "OUT", tmp_path / "xlmt.csv")
    pd.DataFrame({"comment_id": ["a", "b", "c", "d"], "market": ["india"] * 4,
                  "text": ["good phone", "bad battery", "price?", "reviewer answer"],
                  "is_creator": [False, False, False, True]}).to_csv(tmp_path / "raw.csv", index=False)
    out = prelabel.main(classify=fake_pipeline)
    assert list(out.comment_id) == ["a", "b", "c"]          # reviewer replies excluded
    assert list(out.xlmt_label) == ["positive", "negative", "neutral"]
    assert out.xlmt_confidence.between(0, 1).all()
