"""Net reputation scores and charts (Moses's stage).

For each group (market, brand, aspect): R = (P - N) / T, where P and N are the
positive and negative comments and T all comments in the group, neutral
included. R runs from -1 to +1.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ASPECT_ORDER = ["battery", "camera", "price", "performance", "display", "design", "software"]
MARKET_ORDER = ["india", "nepal", "latin_america", "nigeria"]
MARKET_NAME = {"india": "India", "nepal": "Nepal", "latin_america": "Latin America", "nigeria": "Nigeria"}
MIN_CELL, MIN_ASPECT, MIN_BRAND = 20, 50, 100

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3de"
DIVERGING = LinearSegmentedColormap.from_list(
    "red_gray_blue", ["#a3262f", "#d9686d", "#f0efec", "#6da7ec", "#1c5cab"])
MARKET_COLOR = {"india": "#2a78d6", "nepal": "#eb6834", "latin_america": "#1baf7a", "nigeria": "#eda100"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def net(s: pd.Series) -> float:
    return ((s == "positive").sum() - (s == "negative").sum()) / len(s)


def explode_aspects(df: pd.DataFrame) -> pd.DataFrame:
    a = df.assign(aspect=df["aspects"].fillna("").str.split(";")).explode("aspect")
    return a[a.aspect != ""]


def reputation_scores(df: pd.DataFrame, label_col: str = "sentiment") -> pd.DataFrame:
    a = explode_aspects(df)
    parts = [
        df.groupby("market")[label_col].agg(score=net, n="size").reset_index().assign(level="market"),
        df.groupby(["market", "brand"])[label_col].agg(score=net, n="size").reset_index().assign(level="brand"),
        a.groupby(["market", "aspect"])[label_col].agg(score=net, n="size").reset_index().assign(level="aspect"),
        a.groupby(["market", "brand", "aspect"])[label_col].agg(score=net, n="size").reset_index()
         .assign(level="brand_aspect"),
    ]
    return pd.concat(parts, ignore_index=True)[["level", "market", "brand", "aspect", "score", "n"]]


def plot_all(scores: pd.DataFrame, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    _heatmap(scores, out_dir / "fig4_heatmap.png")
    _aspects(scores, out_dir / "fig5_aspects.png")
    _brands(scores, out_dir / "fig6_brands.png")


def _heatmap(scores, path):
    ba = scores[scores.level == "brand_aspect"]
    br = scores[scores.level == "brand"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.4), gridspec_kw={"wspace": 0.62, "hspace": 0.55})
    for ax, mk in zip(axes.flat, MARKET_ORDER):
        brands = br[br.market == mk].sort_values("n", ascending=False)
        brands = brands[brands.n >= MIN_BRAND]
        grid = np.full((len(brands), len(ASPECT_ORDER)), np.nan)
        ns = np.zeros_like(grid)
        for i, b in enumerate(brands.brand):
            for j, a in enumerate(ASPECT_ORDER):
                r = ba[(ba.market == mk) & (ba.brand == b) & (ba.aspect == a)]
                if len(r) and r.n.iloc[0] >= MIN_CELL:
                    grid[i, j], ns[i, j] = r.score.iloc[0], r.n.iloc[0]
        keep = ~np.isnan(grid).all(axis=1)
        grid, ns, brands = grid[keep], ns[keep], brands[keep]
        ax.set_facecolor("#fafaf8")
        im = ax.imshow(grid, cmap=DIVERGING, vmin=-0.6, vmax=0.6, aspect="auto")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:+.2f}\nn={int(ns[i, j])}", ha="center", va="center",
                            fontsize=5.6, color="white" if abs(grid[i, j]) > 0.4 else INK)
        ax.set_xticks(range(len(ASPECT_ORDER)), ASPECT_ORDER, rotation=40, ha="right")
        ax.set_yticks(range(len(brands)), [f"{b} ({n})" for b, n in zip(brands.brand, brands.n)])
        ax.set_xticks(np.arange(-.5, len(ASPECT_ORDER)), minor=True)
        ax.set_yticks(np.arange(-.5, len(brands)), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        ax.set_title(MARKET_NAME[mk], fontsize=9, color=INK)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", shrink=0.45, pad=0.1, aspect=30)
    cb.set_label("Net reputation (−1 to +1)")
    cb.outline.set_visible(False)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _aspects(scores, path):
    asp = scores[(scores.level == "aspect") & (scores.n >= MIN_ASPECT)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    width = 0.2
    x = np.arange(len(ASPECT_ORDER))
    for k, mk in enumerate(MARKET_ORDER):
        vals = [asp[(asp.market == mk) & (asp.aspect == a)].score for a in ASPECT_ORDER]
        y = [v.iloc[0] if len(v) else np.nan for v in vals]
        ax.bar(x + (k - 1.5) * width, y, width * 0.9, color=MARKET_COLOR[mk], label=MARKET_NAME[mk])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(x, ASPECT_ORDER)
    ax.set_ylabel("Net reputation")
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def _brands(scores, path):
    br = scores[(scores.level == "brand") & (scores.n >= MIN_BRAND)]
    mkt = scores[scores.level == "market"].set_index("market").score
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 3.4), sharex=True)
    for ax in axes:
        ax.set_xlim(-0.52, 0.58)
    for ax, mk in zip(axes, MARKET_ORDER):
        b = br[br.market == mk].sort_values("score")
        ax.barh(range(len(b)), b.score, color=MARKET_COLOR[mk], height=0.6)
        for i, v in enumerate(b.score):
            ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.2f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=6.5, color=MUTED)
        ax.axvline(mkt[mk], color=INK, linestyle="--", linewidth=0.9)
        ax.axvline(0, color=MUTED, linewidth=0.6)
        ax.set_yticks(range(len(b)), b.brand)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{MARKET_NAME[mk]}\n(market {mkt[mk]:+.2f})", fontsize=8, color=INK)
        ax.xaxis.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.supxlabel("Net reputation", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
