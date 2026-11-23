"""Train and evaluate the sentiment models (Bibidh's stage).

    python train_models.py

Training data: every customer comment outside the 800-comment test set and
the 40-comment calibration set, with the XLM-T silver label as target (weak
supervision). Test data: the 800 human-reviewed labels (data/labels/test_800.csv).
The TF-IDF vectoriser is fitted inside each cross-validation fold and on the
training set only, so nothing from the test set leaks into training.

Outputs in outputs/: model_results.csv, results_by_market.csv,
confusion_matrix.png, top_terms.png, errors_best.csv, and models/*.joblib.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
(OUT / "models").mkdir(exist_ok=True)
LABELS = ["negative", "neutral", "positive"]
SEED = 42

INK, MUTED = "#1f1f1e", "#6b6a64"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def metrics(y, p) -> dict:
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, labels=LABELS, average="macro", zero_division=0)
    return {"Accuracy": accuracy_score(y, p), "Precision": pr, "Recall": rc, "F1": f1}


def features(df: pd.DataFrame) -> pd.Series:
    """Lemmatised tokens; falls back to the cleaned text when no token is left."""
    tok = df["tokens"].fillna("")
    return tok.where(tok.str.strip() != "", df["clean_text"].fillna(""))


def main() -> None:
    data = pd.read_csv(ROOT / "data/clean_comments.csv")
    test_ids = pd.read_csv(ROOT / "data/labels/test_800.csv")
    calib = pd.read_csv(ROOT / "data/labels/calibration_40.csv")
    test = test_ids[["comment_id", "label", "annotator"]].merge(data, on="comment_id", how="left")
    assert test["text"].notna().all() and len(test) == 800
    train = data[~data.comment_id.isin(set(test_ids.comment_id) | set(calib.comment_id))].copy()
    print(f"train {len(train)} (silver) | test {len(test)} (human)")

    Xtr, ytr = features(train), train["silver_label_xlmt"]
    Xte, yte = features(test), test["label"]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    tfidf = dict(ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    specs = {
        "Naive Bayes + BoW": (Pipeline([("v", CountVectorizer(ngram_range=(1, 2), min_df=2)), ("m", MultinomialNB())]),
                              {"m__alpha": [0.1, 0.3, 1.0]}),
        "Naive Bayes + TF-IDF": (Pipeline([("v", TfidfVectorizer(**tfidf)), ("m", MultinomialNB())]),
                                 {"m__alpha": [0.1, 0.3, 1.0]}),
        "Logistic Regression + TF-IDF": (Pipeline([("v", TfidfVectorizer(**tfidf)),
                                                   ("m", LogisticRegression(max_iter=3000, class_weight="balanced"))]),
                                         {"m__C": [0.3, 1, 3, 10]}),
        "SVM (linear) + TF-IDF": (Pipeline([("v", TfidfVectorizer(**tfidf)),
                                            ("m", LinearSVC(class_weight="balanced"))]),
                                  {"m__C": [0.03, 0.1, 0.3, 1]}),
        "KNN + TF-IDF": (Pipeline([("v", TfidfVectorizer(**tfidf)), ("m", KNeighborsClassifier(metric="cosine"))]),
                         {"m__n_neighbors": [5, 15, 31], "m__weights": ["uniform", "distance"]}),
    }

    rows, preds, best_params = [], {}, {}

    vader = SentimentIntensityAnalyzer()
    def v(t):
        c = vader.polarity_scores(str(t))["compound"]
        return "positive" if c >= 0.05 else "negative" if c <= -0.05 else "neutral"
    preds["VADER (lexicon baseline)"] = test["text"].map(v).values

    for name, (pipe, grid) in specs.items():
        gs = GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)
        gs.fit(Xtr, ytr)
        best_params[name] = {k.split("__")[1]: v_ for k, v_ in gs.best_params_.items()}
        preds[name] = gs.best_estimator_.predict(Xte)
        joblib.dump(gs.best_estimator_, OUT / "models" / f"{name.split(' +')[0].split(' (')[0].replace(' ', '_').lower()}_{'bow' if 'BoW' in name else 'tfidf'}.joblib")
        rows_cv = gs.cv_results_["mean_test_score"].max()
        print(f"{name:32s} cv-F1(silver)={rows_cv:.3f} params={best_params[name]}")

    preds["XLM-T (zero-shot)"] = test["silver_label_xlmt"].values

    for name, p in preds.items():
        rows.append({"Model": name, **metrics(yte, p)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "model_results.csv", index=False)
    print(res.round(3).to_string(index=False))

    best = res.loc[res.F1.idxmax(), "Model"]
    best_classical = res[~res.Model.str.contains("XLM|VADER")].sort_values("F1").iloc[-1]["Model"]

    by_mkt = []
    for name in preds:
        for mk, g in test.groupby("market"):
            idx = g.index
            by_mkt.append({"Model": name, "Market": mk, **metrics(yte[idx], np.asarray(preds[name])[idx])})
    bm = pd.DataFrame(by_mkt)
    bm.to_csv(OUT / "results_by_market.csv", index=False)
    print(bm.pivot(index="Model", columns="Market", values="F1").round(3))

    # English/Spanish subset vs other languages
    enes = test["lang"].isin(["en", "es"])
    lang_rows = []
    for name, p in preds.items():
        p = np.asarray(p)
        row = {"Model": name, "F1 EN/ES": metrics(yte[enes], p[enes])["F1"]}
        if (~enes).any():
            row["F1 other"] = metrics(yte[~enes], p[~enes])["F1"]
        lang_rows.append(row)
    pd.DataFrame(lang_rows).to_csv(OUT / "results_by_language.csv", index=False)
    print(pd.DataFrame(lang_rows).round(3))

    # Annotation checks
    ann = {}
    for who, g in test.groupby("annotator"):
        ann[who] = {"n": len(g), "kept_xlmt_share": float((g.label == g.silver_label_xlmt).mean())}
    ann["calibration_kappa"] = float(cohen_kappa_score(calib.annotator_A, calib.annotator_B_llm))
    ann["calibration_agreement"] = float((calib.annotator_A == calib.annotator_B_llm).mean())
    ann["test_class_counts"] = yte.value_counts().to_dict()
    ann["best_model"], ann["best_classical"], ann["params"] = best, best_classical, best_params
    ann["n_train"], ann["train_class_counts"] = len(train), ytr.value_counts().to_dict()
    (OUT / "evaluation_summary.json").write_text(json.dumps(ann, indent=2))
    print(json.dumps(ann, indent=2))

    # Figure 2: confusion matrices, best model and best classical model
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    from matplotlib.colors import LinearSegmentedColormap
    seq = LinearSegmentedColormap.from_list("blue", ["#f7f9fc", "#9ec5f4", "#2a78d6", "#0d366b"])
    for ax, name in zip(axes, [best, best_classical]):
        cm = confusion_matrix(yte, preds[name], labels=LABELS)
        ax.imshow(cm, cmap=seq, vmin=0, vmax=cm.max())
        for i in range(3):
            for j in range(3):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=10,
                        color="white" if cm[i, j] > cm.max() * 0.55 else INK)
        ax.set_xticks(range(3), LABELS)
        ax.set_yticks(range(3), LABELS)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Human label")
        f1 = res.set_index("Model").loc[name, "F1"]
        ax.set_title(f"{name}\nmacro F1 = {f1:.2f}", fontsize=9, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_confusion.png", dpi=300)
    plt.close(fig)

    # Figure 3: most influential terms per class (logistic regression)
    lr = joblib.load(OUT / "models" / "logistic_regression_tfidf.joblib")
    vocab = np.array(lr.named_steps["v"].get_feature_names_out())
    coefs = lr.named_steps["m"].coef_
    classes = list(lr.named_steps["m"].classes_)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.6))
    colors = {"negative": "#c8323c", "neutral": "#8a8983", "positive": "#2a78d6"}
    terms_out = {}
    for ax, cls in zip(axes, LABELS):
        w = coefs[classes.index(cls)]
        top = np.argsort(w)[-10:]
        terms_out[cls] = list(vocab[top][::-1])
        ax.barh(range(10), w[top], color=colors[cls], height=0.6)
        ax.set_yticks(range(10), vocab[top])
        ax.set_title(cls.capitalize(), fontsize=9, color=INK)
        ax.tick_params(axis="y", labelsize=8, length=0)
        ax.tick_params(axis="x", labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("Weight", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_terms.png", dpi=300)
    plt.close(fig)
    (OUT / "top_terms.json").write_text(json.dumps(terms_out, indent=2, ensure_ascii=False))
    print(terms_out)

    # Error analysis for the best model
    err = test.assign(pred=preds[best])
    err = err[err.pred != err.label][["market", "brand", "text", "label", "pred", "lang"]]
    err.to_csv(OUT / "errors_best.csv", index=False, encoding="utf-8-sig")
    print(pd.crosstab(err.label, err.pred))


if __name__ == "__main__":
    main()
