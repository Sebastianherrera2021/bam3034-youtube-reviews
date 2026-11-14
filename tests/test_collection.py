"""Offline tests: a fake YouTube API stands in for the real one.

Run with:  python -m pytest -q
"""

from __future__ import annotations

import json
import sys

import pandas as pd
import pytest

from src import config
from src import youtube_client as yc
from src.utils import detect_brands, duration_seconds, is_review_title


# ------------------------------------------------------------ fake API
class FakeResp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


def _err(status, reason):
    return FakeResp(status, {"error": {"message": reason, "errors": [{"reason": reason}]}})


VIDEOS = {  # video_id -> (title, duration, n_comments, channel)
    "vidSAM00001": ("Samsung Galaxy A57 Review: Buy or Skip?", "PT12M3S", 260, "UC_A"),
    "vidRED00001": ("Redmi Note 15 Pro Full Review", "PT9M", 180, "UC_A"),
    "vidTEC00001": ("Tecno Camon 40 unboxing & first impressions", "PT8M", 90, "UC_A"),
    "vidSHORT001": ("iPhone 17 review #shorts", "PT45S", 500, "UC_A"),
    "vidVLOG0001": ("My studio tour", "PT20M", 900, "UC_A"),
    "vidOFF00001": ("Infinix Hot 60 review", "PT10M", 0, "UC_A"),  # comments disabled
}


class FakeSession:
    def __init__(self, quota_after=None):
        self.calls = []
        self.quota_after = quota_after

    def get(self, url, params, timeout):
        ep = url.rsplit("/", 1)[-1]
        self.calls.append((ep, dict(params)))
        assert params["key"] == "TESTKEY"
        if self.quota_after is not None and len(self.calls) > self.quota_after:
            return _err(403, "quotaExceeded")
        return getattr(self, "_" + ep)(params)

    def _channels(self, p):
        if p.get("forHandle") == "@missing":
            return FakeResp(200, {"items": []})
        return FakeResp(200, {"items": [{
            "id": "UC_A", "snippet": {"title": "Fake Tech", "country": "NG"},
            "statistics": {"subscriberCount": "1000"},
            "contentDetails": {"relatedPlaylists": {"uploads": "UU_A"}}}]})

    def _search(self, p):
        return FakeResp(200, {"items": [{"snippet": {"channelId": "UC_A"}}]})

    def _playlistItems(self, p):
        ids = list(VIDEOS)
        return FakeResp(200, {"items": [{"contentDetails": {"videoId": v}} for v in ids]})

    def _videos(self, p):
        items = []
        for v in p["id"].split(","):
            title, dur, n, ch = VIDEOS[v]
            items.append({"id": v, "snippet": {"title": title, "channelTitle": "Fake Tech",
                                               "channelId": ch, "publishedAt": "2026-05-01T10:00:00Z"},
                          "contentDetails": {"duration": dur},
                          "statistics": {"commentCount": str(n), "viewCount": "1000"}})
        return FakeResp(200, {"items": items})

    def _commentThreads(self, p):
        v = p["videoId"]
        if v == "vidOFF00001":
            return _err(403, "commentsDisabled")
        total = VIDEOS[v][2]
        ch = VIDEOS[v][3]
        start = int(p.get("pageToken", 0))
        end = min(start + 100, total)
        items = []
        for i in range(start, end):
            text = f"Great battery, day {i}!" if i % 50 else "   "  # every 50th is blank
            thread = {"snippet": {"totalReplyCount": 1, "topLevelComment": {
                "id": f"{v}-c{i}",
                "snippet": {"textOriginal": text, "publishedAt": "2026-05-02T10:00:00Z",
                            "likeCount": i, "authorDisplayName": "SECRET NAME",
                            "authorChannelId": {"value": "UC_SECRET"}}}}}
            if i % 10 == 0:
                thread["replies"] = {"comments": [{"id": f"{v}-r{i}", "snippet": {
                    "textOriginal": f"reply {i}", "publishedAt": "2026-05-03T10:00:00Z",
                    "likeCount": 0, "authorDisplayName": "SECRET NAME",
                    "authorChannelId": {"value": ch}}}]}  # the reviewer answers
            items.append(thread)
        payload = {"items": items}
        if end < total:
            payload["nextPageToken"] = str(end)
        return FakeResp(200, payload)


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point every path in config to a temporary folder."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(config, "RAW_DIR", tmp_path / "data" / "raw")
    monkeypatch.setattr(config, "LOG_DIR", tmp_path / "data" / "logs")
    monkeypatch.setattr(config, "CHANNELS_CSV", tmp_path / "channels.csv")
    monkeypatch.setattr(config, "CANDIDATES_CSV", tmp_path / "data" / "videos_candidates.csv")
    monkeypatch.setattr(config, "VIDEOS_CSV", tmp_path / "videos.csv")
    monkeypatch.setattr(config, "RAW_COMMENTS_CSV", tmp_path / "data" / "raw_comments.csv")
    monkeypatch.setattr(config, "DATA_CARD_MD", tmp_path / "data" / "data_card.md")
    monkeypatch.setattr(config, "TARGET_PER_MARKET", 300)
    monkeypatch.setattr(config, "MIN_COMMENTS_PER_VIDEO", 40)
    monkeypatch.setenv("YOUTUBE_API_KEY", "TESTKEY")
    pd.DataFrame([{"market": "nigeria", "channel_name": "Fake Tech", "handle": "@missing", "channel_id": "", "notes": ""}]) \
        .to_csv(tmp_path / "channels.csv", index=False)
    return tmp_path


_ORIG_INIT = yc.YouTubeClient.__init__


def _use_fake(monkeypatch, session):
    def init(self, api_key, **kw):
        _ORIG_INIT(self, api_key, session=session, log_dir=config.LOG_DIR)
    monkeypatch.setattr(yc.YouTubeClient, "__init__", init)


# ------------------------------------------------------------ helpers
def test_brand_detection():
    assert detect_brands("Redmi Note 15 Pro review") == ["Xiaomi"]
    assert detect_brands("Infinix Note 50 vs Samsung Galaxy A57") == ["Infinix", "Samsung"]
    assert detect_brands("Tecno Spark 40") == ["Tecno"]
    assert detect_brands("My studio tour") == []
    assert detect_brands("Note 50 after 30 days") == ["Infinix"]   # weak alias as fallback
    assert detect_brands("Vivo V50 review") == ["Vivo"]
    assert detect_brands("Moto G85 review en español") == ["Motorola"]


def test_review_title_and_duration():
    assert is_review_title("Samsung A57 Review: Buy or Skip?")
    assert is_review_title("Reseña Xiaomi 15T: lo bueno y lo malo")
    assert not is_review_title("Pixel Buds Pro 2 review")
    assert not is_review_title("Spotify vs Apple Music vs YouTube Music: Comparativa 2025")
    assert detect_brands("Use mi PS5 como una PC") == []
    assert not is_review_title("My studio tour")
    assert duration_seconds("PT1M52S") == 112
    assert duration_seconds("PT1H2M") == 3720
    assert duration_seconds("") == 0


# ------------------------------------------------------------ end to end
def test_find_then_collect(project, monkeypatch, capsys):
    import collect
    import find_videos

    session = FakeSession()
    _use_fake(monkeypatch, session)

    monkeypatch.setattr(sys, "argv", ["find_videos.py"])
    find_videos.main()
    videos = pd.read_csv(config.VIDEOS_CSV)
    # Shorts, non-reviews and videos without enough comments are left out
    assert set(videos.video_id) == {"vidSAM00001", "vidRED00001", "vidTEC00001"}
    assert set(videos.brand) == {"Samsung", "Xiaomi", "Tecno"}
    # handle "@missing" fell back to a search by name (100 units)
    assert any(ep == "search" for ep, _ in session.calls)

    # add the comments-disabled video by hand, as a teammate might
    extra = pd.DataFrame([{"market": "nigeria", "video_id": "vidOFF00001", "brand": "Infinix",
                           "channel": "Fake Tech", "title": "Infinix Hot 60 review"}])
    pd.concat([extra, videos]).to_csv(config.VIDEOS_CSV, index=False)

    monkeypatch.setattr(sys, "argv", ["collect.py"])
    collect.main()
    df = pd.read_csv(config.RAW_COMMENTS_CSV)

    # no author information anywhere
    assert not any("author" in c.lower() for c in df.columns)
    raw_text = config.RAW_COMMENTS_CSV.read_text(encoding="utf-8-sig")
    assert "SECRET" not in raw_text
    # target respected and spread across videos (cap = min(300/4*1.5, 25% of 300) = 75)
    assert (~df.is_creator).sum() <= 300
    assert df[~df.is_creator].groupby("video_id").size().max() <= 75
    assert df.video_id.nunique() == 3
    # no empty texts, metadata joined, replies flagged
    assert (df.text.str.strip() != "").all()
    assert set(df.macro_region) == {"West Africa"}
    assert df.is_reply.any()
    # reviewer replies are flagged and do not count toward the per-video cap
    assert df.is_creator.any() and not df[~df.is_reply].is_creator.any()
    assert (~df.is_creator).groupby(df.video_id).sum().max() <= 75
    assert "UC_A" not in raw_text
    # the 403 went to the error log, not into the data
    errors = pd.read_csv(config.LOG_DIR / "errors.csv")
    assert "commentsDisabled" in set(errors.reason)
    assert "TESTKEY" not in (config.LOG_DIR / "errors.csv").read_text()
    assert config.DATA_CARD_MD.exists()


def test_resume_after_quota(project, monkeypatch):
    import collect

    pd.DataFrame([
        {"market": "nigeria", "video_id": "vidSAM00001", "brand": "Samsung", "channel": "F", "title": "t"},
        {"market": "nigeria", "video_id": "vidRED00001", "brand": "Xiaomi", "channel": "F", "title": "t"},
    ]).to_csv(config.VIDEOS_CSV, index=False)

    # first run: the API says quotaExceeded after 1 call -> only video 1 finishes
    _use_fake(monkeypatch, FakeSession(quota_after=1))
    monkeypatch.setattr(sys, "argv", ["collect.py"])
    collect.main()
    done_first = sorted(p.stem for p in (config.RAW_DIR / "nigeria").glob("*.jsonl"))

    # second run with fresh quota continues where it stopped
    session = FakeSession()
    _use_fake(monkeypatch, session)
    collect.main()
    done_second = sorted(p.stem for p in (config.RAW_DIR / "nigeria").glob("*.jsonl"))
    assert done_first == ["vidSAM00001"]
    assert set(done_second) == {"vidSAM00001", "vidRED00001"}
    # finished videos were not downloaded again
    asked = [p["videoId"] for ep, p in session.calls if ep == "commentThreads"]
    for v in done_first:
        assert v not in asked


def test_missing_key_message(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="YOUTUBE_API_KEY"):
        yc.YouTubeClient("")


def test_partial_video_is_kept(project, monkeypatch):
    """A page that keeps failing mid-video keeps the comments already read."""
    import collect

    class Flaky(FakeSession):
        def _commentThreads(self, p):
            if p.get("pageToken") == "100":
                return _err(400, "processingFailure")
            return super()._commentThreads(p)

    monkeypatch.setattr(yc.time, "sleep", lambda s: None)
    monkeypatch.setattr(config, "TARGET_PER_MARKET", 2000)
    pd.DataFrame([{"market": "nigeria", "video_id": "vidSAM00001", "brand": "Samsung",
                   "channel": "F", "title": "t"}]).to_csv(config.VIDEOS_CSV, index=False)
    _use_fake(monkeypatch, Flaky())
    monkeypatch.setattr(sys, "argv", ["collect.py"])
    collect.main()
    df = pd.read_csv(config.RAW_COMMENTS_CSV)
    assert 0 < len(df) < 260          # first page kept, the rest skipped
    assert (config.RAW_DIR / "nigeria" / "vidSAM00001.jsonl").exists()


def test_pick_balanced_spreads_channels_and_brands():
    from find_videos import pick_balanced
    rows = []
    for i in range(6):   # big channel: 6 Samsung/Xiaomi videos with many comments
        rows.append({"channel_id": "BIG", "brand": "Samsung" if i % 2 else "Xiaomi", "comment_count": 1000 - i})
    rows += [{"channel_id": "SMALL", "brand": "Tecno", "comment_count": 50},
             {"channel_id": "SMALL", "brand": "Samsung", "comment_count": 40},
             {"channel_id": "MID", "brand": "Infinix", "comment_count": 200}]
    df = pd.DataFrame(rows)
    picked = df.loc[pick_balanced(df, 6)]
    assert picked.channel_id.value_counts().max() <= 3       # BIG cannot take everything
    assert {"SMALL", "MID"} <= set(picked.channel_id)
    assert {"Tecno", "Infinix", "Samsung", "Xiaomi"} <= set(picked.brand)


def test_interleave_channels():
    from collect import interleave_channels
    v = pd.DataFrame({"video_id": list("abcde"), "channel": ["BIG"] * 4 + ["SMALL"],
                      "channel_id": ["B"] * 4 + ["S"]})
    assert list(interleave_channels(v).video_id[:2]) == ["a", "e"]


def test_channel_cap_spreads_comments(project, monkeypatch):
    """One big channel cannot fill a market while other channels have comments."""
    import collect
    monkeypatch.setattr(config, "TARGET_PER_MARKET", 300)
    monkeypatch.setattr(config, "MAX_SHARE_PER_CHANNEL", 0.35)   # 105 per channel
    monkeypatch.setattr(config, "MAX_SHARE_PER_VIDEO", 1.0)
    pd.DataFrame([
        {"market": "nigeria", "video_id": "vidSAM00001", "brand": "Samsung", "channel": "Big", "channel_id": "UC_BIG", "title": "t"},
        {"market": "nigeria", "video_id": "vidRED00001", "brand": "Xiaomi", "channel": "Big", "channel_id": "UC_BIG", "title": "t"},
        {"market": "nigeria", "video_id": "vidTEC00001", "brand": "Tecno", "channel": "Small", "channel_id": "UC_SMALL", "title": "t"},
    ]).to_csv(config.VIDEOS_CSV, index=False)
    _use_fake(monkeypatch, FakeSession())
    monkeypatch.setattr(sys, "argv", ["collect.py"])
    collect.main()
    df = pd.read_csv(config.RAW_COMMENTS_CSV)
    c = df[~df.is_creator]
    # Small channel only has ~90 comments, so the second pass lets Big fill the rest
    assert c.groupby("channel").size()["Small"] > 50
    assert len(c) == 300
    assert "country" in df and set(df.country) == {"NG"}
