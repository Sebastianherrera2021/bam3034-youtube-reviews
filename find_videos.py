"""Step 1 - find candidate review videos for each market.

Reads channels.csv (market, channel_name, handle, channel_id), resolves each
channel (by ID, then @handle, then name search), adds local channels found by
searching YouTube in every country of the market (config.MARKETS discovery),
scans its recent uploads and keeps phone reviews that name a brand and have
enough comments. It pre-selects VIDEOS_PER_MARKET videos per market, spread
across brands, and writes:

    data/channels_resolved.csv   which channel each row matched (check it!)
    data/videos_candidates.csv   every candidate, with selected = 1 or 0
    videos.csv                   only the selected ones -> input of collect.py

Review videos.csv with your teammates before running collect.py: change
selected rows, fix a brand, or add a video by hand (video_id, market, brand).

Usage:
    python find_videos.py                 # all markets
    python find_videos.py --market nepal  # one market
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import pandas as pd

from src import config
from src.utils import detect_brands, duration_seconds, is_review_title, load_api_key
from src.youtube_client import ApiError, QuotaExceeded, YouTubeClient

MIN_DURATION_S = 181  # anything shorter is a Short, not a review


def pick_balanced(cands: pd.DataFrame, k: int) -> pd.Index:
    """Spread the k picks over channels first, then over brands.

    Channels take turns (so one big creator cannot fill the market). On its
    turn a channel gives its most-commented video of a brand not picked yet
    in this market, or, if every brand it covers is taken, its most-commented
    remaining video.
    """
    by_channel = {c: g.sort_values("comment_count", ascending=False)
                  for c, g in cands.groupby("channel_id")}
    order = sorted(by_channel, key=lambda c: -by_channel[c].comment_count.sum())
    picked, brands = [], set()
    while len(picked) < k and any(len(g) for g in by_channel.values()):
        for c in order:
            g = by_channel[c]
            if len(picked) >= k or g.empty:
                continue
            fresh = g[~g.brand.isin(brands)]
            idx = (fresh if not fresh.empty else g).index[0]
            picked.append(idx)
            brands.add(g.loc[idx, "brand"])
            by_channel[c] = g.drop(idx)
    return pd.Index(picked)


def channel_country(info: dict, market: str) -> str:
    """Country used in the analysis: the channel's own country when it belongs to
    the market, otherwise the market's default (e.g. a Colombian creator whose
    channel is registered in Panama)."""
    m = config.MARKETS[market]
    c = info.get("channel_country", "")
    return c if c in m["countries"] else m["region"]


def discover_channels(client: YouTubeClient, market: str, known: set[str]) -> list[dict]:
    """Search review videos in every country of the market and keep the largest
    new channels that YouTube registers in one of those countries."""
    m = config.MARKETS[market]
    if not m["discovery"]:
        return []
    found: list[str] = []
    for country in m["countries"]:
        for q in m["discovery"]:
            found += client.search_video_channels(q, country, config.MIN_PUBLISHED, m["languages"][0])
    new = [c for c in dict.fromkeys(found) if c not in known]
    details = [d for d in client.channel_details(new)
               if d["channel_country"] in m["countries"] and d["subscribers"] >= config.MIN_SUBSCRIBERS]
    details = sorted(details, key=lambda d: -d["subscribers"])[:config.DISCOVERED_PER_MARKET]
    print(f"[{market}] discovered {len(details)} new channels from {len(new)} candidates")
    return [{"market": market, "asked_for": "", "source": "discovered", **d,
             "country": d["channel_country"]} for d in details]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", choices=list(config.MARKETS), help="only this market")
    args = ap.parse_args()

    client = YouTubeClient(load_api_key())
    channels = pd.read_csv(config.CHANNELS_CSV, dtype=str).fillna("")
    if args.market:
        channels = channels[channels.market == args.market]
    config.DATA_DIR.mkdir(exist_ok=True)

    resolved, rows = [], []
    try:
        # 1. channels listed by the team
        for _, ch in channels.iterrows():
            region = config.MARKETS[ch.market]["region"]
            try:
                info = client.resolve_channel(channel_id=ch.get("channel_id", ""), handle=ch.handle,
                                              name=ch.channel_name, region=region)
            except ApiError as e:
                print(f"  ! {ch.channel_name}: {e}")
                continue
            if not info:
                print(f"  ! {ch.channel_name}: channel not found, check the handle in channels.csv")
                continue
            resolved.append({"market": ch.market, "asked_for": ch.channel_name, "source": "listed",
                             **info, "country": channel_country(info, ch.market)})

        # 2. more local channels found by searching YouTube in each country of the market
        markets = [args.market] if args.market else list(config.MARKETS)
        for m in markets:
            resolved += discover_channels(client, m, {r["channel_id"] for r in resolved})

        # 3. recent uploads of every channel
        for info in resolved:
            print(f"[{info['market']}] {info['channel_title']} ({info['country']}, {info['source']})")
            ids = list(client.iter_uploads(info["uploads_playlist"], config.UPLOADS_TO_SCAN))
            for v in client.video_details(ids):
                brands = detect_brands(v["title"])
                rows.append({
                    "market": info["market"], "country": info["country"], **v,
                    "brand": brands[0] if brands else "",
                    "other_brands": "|".join(brands[1:]),
                    "is_review": is_review_title(v["title"]),
                    "duration_s": duration_seconds(v["duration"]),
                })
    except QuotaExceeded as e:
        print(f"Quota reached, saving what we have: {e}")

    pd.DataFrame(resolved).to_csv(config.DATA_DIR / "channels_resolved.csv", index=False)
    if not rows:
        print("No videos found.")
        return

    df = pd.DataFrame(rows).drop_duplicates("video_id")
    ok = (df.brand != "") & df.is_review & (df.duration_s >= MIN_DURATION_S) \
        & (df.comment_count >= config.MIN_COMMENTS_PER_VIDEO) \
        & (df.published_at >= config.MIN_PUBLISHED)
    cands = df[ok].copy()
    cands["selected"] = 0
    for market, g in cands.groupby("market"):
        cands.loc[pick_balanced(g, config.VIDEOS_PER_MARKET), "selected"] = 1

    cols = ["selected", "market", "country", "video_id", "brand", "other_brands", "title", "channel",
            "channel_id", "published_at", "comment_count", "view_count", "duration_s"]
    cands = cands[cols].sort_values(["market", "selected", "comment_count"], ascending=[True, False, False])
    cands.to_csv(config.CANDIDATES_CSV, index=False, encoding="utf-8-sig")
    cands[cands.selected == 1].drop(columns="selected").to_csv(config.VIDEOS_CSV, index=False, encoding="utf-8-sig")

    summary = cands.groupby("market").agg(candidates=("video_id", "size"),
                                          selected=("selected", "sum"),
                                          comments_in_selected=("comment_count",
                                                                lambda s: s[cands.loc[s.index, "selected"] == 1].sum()))
    print("\n", summary.to_string())
    print(f"\nQuota used: {client.units_used} units. Review {config.VIDEOS_CSV.name} before collecting.")


if __name__ == "__main__":
    main()
