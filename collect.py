"""Step 2 - download the comments of the videos listed in videos.csv.

For each market it collects up to TARGET_PER_MARKET comments, capping each
video so that the comments are spread over several videos and brands.

Every finished video is saved as data/raw/<market>/<video_id>.jsonl, so if the
run stops (quota, network, Ctrl+C) just run it again: finished videos are
skipped. At the end it builds the hand-off file for Aakash:

    data/raw_comments.csv   one row per comment, no author names
    data/data_card.md       counts by market, brand and channel

Usage:
    python collect.py                  # all markets
    python collect.py --market nigeria
    python collect.py --build-only     # only rebuild raw_comments.csv
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from src import config
from src.utils import load_api_key
from src.youtube_client import ApiError, QuotaExceeded, YouTubeClient

SKIP_REASONS = {"commentsDisabled", "videoNotFound", "forbidden"}


def video_file(market: str, video_id: str) -> Path:
    return config.RAW_DIR / market / f"{video_id}.jsonl"


def count_lines(path: Path) -> int:
    """Customer comments saved for a video (reviewer replies not counted)."""
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if not json.loads(line).get("is_creator"))


def per_video_cap(n_videos: int) -> int:
    """Enough room to reach the target even if some videos fall short,
    but never more than MAX_SHARE_PER_VIDEO of the market."""
    even = math.ceil(config.TARGET_PER_MARKET / max(n_videos, 1) * 1.5)
    return max(50, min(even, int(config.TARGET_PER_MARKET * config.MAX_SHARE_PER_VIDEO)))


def collect_video(client: YouTubeClient, market: str, video_id: str, cap: int,
                  channel_id: str = "") -> int:
    """Download up to `cap` comments of one video; returns how many were saved."""
    final = video_file(market, video_id)
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_suffix(".part")
    n = 0
    with part.open("w", encoding="utf-8") as f:
        try:
            for c in client.iter_comments(video_id, include_replies=config.INCLUDE_REPLIES,
                                          creator_channel_id=channel_id):
                if not c["text"].strip():
                    continue
                if c["is_creator"]:
                    f.write(json.dumps(c, ensure_ascii=False) + "\n")
                    continue  # kept and flagged, but not counted toward the cap
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
                n += 1
                if n >= cap:
                    break
        except ApiError as e:
            # A page failed after retries. Keep what was already read from this
            # video instead of losing it; nothing is lost if nothing was read.
            if n == 0 or e.reason in SKIP_REASONS:
                raise
            print(f"    ! {video_id}: stopped at {n} comments ({e.reason}), keeping them")
    part.replace(final)  # only finished videos get the .jsonl name
    return n


def interleave_channels(videos: pd.DataFrame) -> pd.DataFrame:
    """Order videos so channels take turns; small channels are not left for last."""
    key = "channel_id" if "channel_id" in videos and videos.channel_id.ne("").all() else "channel"
    turn = videos.groupby(key).cumcount()
    return videos.assign(_turn=turn).sort_values("_turn", kind="stable").drop(columns="_turn")


def collect_market(client: YouTubeClient, market: str, videos: pd.DataFrame) -> int:
    """Collect until the market target, spreading comments over videos and channels.

    First pass: no channel may exceed MAX_SHARE_PER_CHANNEL of the target.
    Second pass, only if the market is still short: the videos skipped by that
    rule are collected too, so the target is met when the data allows it.
    """
    videos = interleave_channels(videos)
    cap = per_video_cap(len(videos))
    ch_cap = int(config.TARGET_PER_MARKET * config.MAX_SHARE_PER_CHANNEL)
    key = "channel_id" if "channel_id" in videos and videos.channel_id.ne("").all() else "channel"
    per_channel: dict[str, int] = {}
    total = 0
    print(f"\n[{market}] {len(videos)} videos, target {config.TARGET_PER_MARKET}, "
          f"cap {cap} per video and {ch_cap} per channel")
    skipped = []
    for pass_no in (1, 2):
        todo = videos if pass_no == 1 else skipped
        if pass_no == 2:
            if total >= config.TARGET_PER_MARKET or not len(skipped):
                break
            print(f"  second pass: market short ({total}), relaxing the channel cap")
        for _, v in (todo.iterrows() if pass_no == 1 else iter(todo)):
            if total >= config.TARGET_PER_MARKET:
                break
            ch = v[key]
            room = config.TARGET_PER_MARKET - total
            if pass_no == 1:
                if per_channel.get(ch, 0) >= ch_cap:
                    skipped.append((None, v))
                    continue
                room = min(room, ch_cap - per_channel.get(ch, 0))
            path = video_file(market, v.video_id)
            if path.exists():
                n = count_lines(path)
                print(f"  = {v.video_id} already saved ({n})")
            else:
                try:
                    n = collect_video(client, market, v.video_id, min(cap, room),
                                      channel_id=v.get("channel_id", ""))
                    print(f"  + {v.video_id} {n:>4} comments  {str(v.get('title', ''))[:60]}")
                except ApiError as e:
                    if e.reason in SKIP_REASONS:
                        print(f"  - {v.video_id} skipped ({e.reason}); see data/logs/errors.csv")
                        continue
                    raise
            per_channel[ch] = per_channel.get(ch, 0) + n
            total += n
    status = "OK" if total >= config.TARGET_PER_MARKET else "SHORT - add videos to videos.csv"
    print(f"  {market}: {total} comments [{status}]")
    return total


def build_dataset(videos: pd.DataFrame) -> pd.DataFrame:
    """Join every saved comment with its video metadata and clean duplicates."""
    records = []
    for _, v in videos.iterrows():
        path = video_file(v.market, v.video_id)
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as f:
            for line in f:
                records.append(json.loads(line))
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    if "country" not in videos:
        videos = videos.assign(country=videos.market.map(lambda m: config.MARKETS[m]["region"]))
    meta = videos[["video_id", "market", "country", "brand", "channel", "title"]].rename(columns={"title": "video_title"})
    df = df.merge(meta, on="video_id", how="left")
    if "is_creator" not in df:
        df["is_creator"] = False
    df["is_creator"] = df.is_creator.fillna(False).astype(bool)
    df["macro_region"] = df.market.map(lambda m: config.MARKETS[m]["macro_region"])

    before = len(df)
    df["text"] = df.text.str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[df.text != ""]
    df = df.drop_duplicates("comment_id")
    # Same text repeated inside one video ("first", copy-paste spam) is flagged,
    # not dropped: short genuine opinions also repeat, so Aakash decides.
    key = df.video_id + "|" + df.text.str.lower()
    df["dup_text_in_video"] = key.duplicated(keep="first")
    print(f"\nDataset: {before} rows -> {len(df)} after removing empty and duplicate comment IDs "
          f"({int(df.dup_text_in_video.sum())} repeated texts flagged)")

    cols = ["comment_id", "market", "country", "macro_region", "channel", "video_id", "video_title",
            "brand", "text", "published_at", "like_count", "reply_count", "is_reply", "parent_id",
            "is_creator", "dup_text_in_video"]
    return df[cols].reset_index(drop=True)


def write_data_card(df: pd.DataFrame, units: int) -> None:
    lines = ["# Data card - raw_comments.csv", "",
             f"Rows: {len(df)}  ",
             f"Comments dated {df.published_at.min()[:10]} to {df.published_at.max()[:10]}  ",
             f"Source: YouTube Data API v3, commentThreads.list (quota used in last run: {units} units)  ",
             "Author names and author channel IDs are not stored.", "",
             "## Comments by market", "",
             df.groupby(["macro_region", "market"]).size().rename("comments").to_frame().to_markdown(), "",
             "## Comments by market and channel country", "",
             pd.crosstab(df.country, df.market, margins=True).to_markdown(), "",
             "## Comments by market and brand", "",
             pd.crosstab(df.brand, df.market, margins=True).to_markdown(), "",
             "## Videos and channels by market", "",
             df.groupby("market").agg(videos=("video_id", "nunique"), channels=("channel", "nunique"),
                                      replies_share=("is_reply", "mean")).round(2).to_markdown(), ""]
    config.DATA_CARD_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--market", choices=list(config.MARKETS))
    ap.add_argument("--build-only", action="store_true", help="skip the API, only rebuild the CSV")
    args = ap.parse_args()

    videos = pd.read_csv(config.VIDEOS_CSV, dtype=str).fillna("")
    if "selected" in videos.columns:
        videos = videos[videos.selected.isin(["1", "1.0", "True", "true"])]
    unknown = set(videos.market) - set(config.MARKETS)
    if unknown:
        raise SystemExit(f"Unknown market(s) in videos.csv: {unknown}")

    units = 0
    if not args.build_only:
        client = YouTubeClient(load_api_key())
        markets = [args.market] if args.market else list(config.MARKETS)
        try:
            for m in markets:
                if (videos.market == m).any():
                    collect_market(client, m, videos[videos.market == m])
        except QuotaExceeded as e:
            print(f"\nQuota reached ({e}). Run again tomorrow: finished videos are kept.")
        except KeyboardInterrupt:
            print("\nStopped by user. Run again to continue.")
        except ApiError as e:
            print(f"\nAPI error ({e}). Saving what was collected; run again to continue.")
        units = client.units_used

    df = build_dataset(videos)
    if df.empty:
        print("No comments saved yet.")
        return
    df.to_csv(config.RAW_COMMENTS_CSV, index=False, encoding="utf-8-sig")
    write_data_card(df, units)
    print(df.groupby("market").size().to_string())
    print(f"\nSaved {config.RAW_COMMENTS_CSV} and {config.DATA_CARD_MD}. Quota used: {units} units.")


if __name__ == "__main__":
    main()
