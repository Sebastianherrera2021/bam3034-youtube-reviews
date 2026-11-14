"""Streamlit interface for the project (Sebastian).

    pip install -r requirements-app.txt
    streamlit run app.py

Tabs:
  1. Classify a comment   - Feature 3: any new comment -> positive / negative / neutral
  2. Explore the data     - the collected comments by market, brand and channel
  3. Reputation scores    - Feature 4, once Wesley's outputs/reputation_scores.csv exists
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from pipeline import active_model, classify_detailed
from src import config

st.set_page_config(page_title="Smartphone reputation from YouTube reviews", layout="wide")
st.title("Smartphone reputation from YouTube reviews")
st.caption("BAM-3034 · India, Nepal, Colombia and Nigeria · comments collected with the YouTube Data API v3")

model = active_model()
st.sidebar.markdown(f"**Classifier:** {getattr(model, 'NAME', model.__name__)}")
st.sidebar.markdown("Author names are never stored. Replies written by the reviewer are excluded from the analysis.")


@st.cache_data
def load_comments() -> pd.DataFrame:
    path = config.DATA_DIR / "scored_comments.csv"
    if not path.exists():
        path = config.RAW_COMMENTS_CSV
    df = pd.read_csv(path)
    if "is_creator" in df:
        df = df[~df.is_creator.astype(bool)]
    return df


tab1, tab2, tab3 = st.tabs(["Classify a comment", "Explore the data", "Reputation scores"])

with tab1:
    text = st.text_area("Paste a comment in English or Spanish", height=120,
                        placeholder="The battery is great but the camera is disappointing")
    if st.button("Classify", type="primary"):
        out = classify_detailed(text)
        colour = {"positive": "green", "negative": "red", "neutral": "gray"}[out["label"]]
        st.markdown(f"### :{colour}[{out['label'].upper()}]")
        st.caption(f"Decided by: {out['model']}")
        if out["clean_text"] and out["clean_text"] != text.strip():
            st.text(f"Text after cleaning: {out['clean_text'][:300]}")

with tab2:
    if not config.RAW_COMMENTS_CSV.exists():
        st.info("No data yet: run find_videos.py and collect.py, or the GitHub Actions workflow.")
    else:
        df = load_comments()
        c1, c2 = st.columns(2)
        markets = c1.multiselect("Market", sorted(df.market.unique()), default=sorted(df.market.unique()))
        brands = c2.multiselect("Brand", sorted(df.brand.dropna().unique()))
        view = df[df.market.isin(markets)]
        if brands:
            view = view[view.brand.isin(brands)]

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Comments", f"{len(view):,}")
        k2.metric("Videos", view.video_id.nunique())
        k3.metric("Channels", view.channel.nunique())
        k4.metric("Brands", view.brand.nunique())

        st.subheader("Comments by brand and market")
        st.bar_chart(pd.crosstab(view.brand, view.market))
        if "sentiment" in view:
            st.subheader("Sentiment by market")
            st.bar_chart(pd.crosstab(view.market, view.sentiment, normalize="index"))
        st.subheader("Sample of comments")
        cols = [c for c in ["market", "brand", "channel", "text", "sentiment", "like_count"] if c in view]
        st.dataframe(view[cols].sample(min(50, len(view)), random_state=0), width="stretch")

with tab3:
    path = config.ROOT / "outputs" / "reputation_scores.csv"
    if not path.exists():
        st.info("Reputation scores appear here once src/scores.py (Wesley) has produced "
                "outputs/reputation_scores.csv. Run `python pipeline.py`.")
    else:
        scores = pd.read_csv(path)
        st.dataframe(scores, width="stretch")
        for png in sorted((config.ROOT / "outputs").glob("*.png")):
            st.image(str(png), caption=png.stem.replace("_", " "))
