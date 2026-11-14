"""Small wrapper around the YouTube Data API v3.

It does three things the raw API does not:
1. counts quota units and stops before the daily limit,
2. retries temporary errors (HTTP 429/500/503) with a back-off,
3. writes every API error to data/logs/errors.csv instead of letting it end up
   inside the dataset (the "HttpError 403" noise we had to clean in Lab 2).

Only the endpoints the project needs are wrapped. Author names and channel IDs
of commenters are never read from the responses.
"""

from __future__ import annotations

import csv
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import requests

from . import config

API_URL = "https://www.googleapis.com/youtube/v3/"


class QuotaExceeded(RuntimeError):
    """Daily quota reached, either by our own count or by the API."""


class ApiError(RuntimeError):
    """An error that retrying will not fix (bad key, disabled comments, ...)."""

    def __init__(self, status: int, reason: str, message: str):
        super().__init__(f"{status} {reason}: {message}")
        self.status = status
        self.reason = reason


class YouTubeClient:
    def __init__(self, api_key: str, session: requests.Session | None = None,
                 log_dir: Path = config.LOG_DIR, max_retries: int = 4):
        if not api_key:
            raise ValueError("YOUTUBE_API_KEY is empty. Locally: copy .env.example to .env and add your key. "
                             "On GitHub Actions: add the repo secret YOUTUBE_API_KEY "
                             "(Settings -> Secrets and variables -> Actions).")
        self.api_key = api_key
        self.session = session or requests.Session()
        self.max_retries = max_retries
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.units_used = 0

    # ------------------------------------------------------------------ core
    def _get(self, endpoint: str, params: dict) -> dict:
        cost = config.QUOTA_COST.get(endpoint, 1)
        if self.units_used + cost > config.DAILY_QUOTA:
            raise QuotaExceeded(f"Stopping at {self.units_used} units to stay under the daily quota.")

        params = {**params, "key": self.api_key}
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.get(API_URL + endpoint, params=params, timeout=30)
            except requests.RequestException as exc:  # network hiccup
                self._log_error(endpoint, params, 0, "network", str(exc))
                if attempt == self.max_retries:
                    raise
                time.sleep(2 ** attempt)
                continue

            self.units_used += cost
            self._log_quota(endpoint, cost)

            if resp.status_code == 200:
                return resp.json()

            reason, message = _error_details(resp)
            self._log_error(endpoint, params, resp.status_code, reason, message)
            if reason in {"quotaExceeded", "dailyLimitExceeded"}:
                raise QuotaExceeded(message)
            # 400 processingFailure is a known transient error of commentThreads
            transient = resp.status_code in {429, 500, 503} or reason == "processingFailure"
            if transient and attempt < self.max_retries:
                time.sleep(2 ** attempt)
                continue
            raise ApiError(resp.status_code, reason, message)
        raise RuntimeError("unreachable")

    # ------------------------------------------------------------- channels
    def resolve_channel(self, channel_id: str = "", handle: str = "", name: str = "",
                        region: str = "") -> dict | None:
        """Find a channel by ID or @handle (1 unit) or, failing that, by name (100 units)."""
        if channel_id:
            data = self._get("channels", {"part": "id,snippet,contentDetails,statistics",
                                          "id": channel_id})
            if data.get("items"):
                return _channel_record(data["items"][0])
        if handle:
            data = self._get("channels", {
                "part": "id,snippet,contentDetails,statistics",
                "forHandle": handle if handle.startswith("@") else "@" + handle,
            })
            if data.get("items"):
                return _channel_record(data["items"][0])
        if name:
            params = {"part": "snippet", "q": name, "type": "channel", "maxResults": 1}
            if region:
                params["regionCode"] = region
            data = self._get("search", params)
            if data.get("items"):
                channel_id = data["items"][0]["snippet"]["channelId"]
                full = self._get("channels", {"part": "id,snippet,contentDetails,statistics",
                                              "id": channel_id})
                if full.get("items"):
                    return _channel_record(full["items"][0])
        return None

    def search_video_channels(self, query: str, region: str, published_after: str,
                              language: str = "") -> list[str]:
        """Channels that posted videos matching `query` for viewers in `region` (100 units)."""
        params = {"part": "snippet", "q": query, "type": "video", "regionCode": region,
                  "maxResults": 50, "publishedAfter": published_after + "T00:00:00Z"}
        if language:
            params["relevanceLanguage"] = language
        data = self._get("search", params)
        return list(dict.fromkeys(i["snippet"]["channelId"] for i in data.get("items", [])))

    def channel_details(self, channel_ids: list[str]) -> list[dict]:
        """Country, subscribers and uploads playlist of up to 50 channels per call (1 unit)."""
        out = []
        for i in range(0, len(channel_ids), 50):
            data = self._get("channels", {"part": "id,snippet,contentDetails,statistics",
                                          "id": ",".join(channel_ids[i:i + 50])})
            out += [_channel_record(item) for item in data.get("items", [])]
        return out

    def iter_uploads(self, uploads_playlist: str, max_items: int) -> Iterator[str]:
        """Yield the video IDs of a channel's most recent uploads."""
        token, seen = None, 0
        while seen < max_items:
            params = {"part": "contentDetails", "playlistId": uploads_playlist, "maxResults": 50}
            if token:
                params["pageToken"] = token
            data = self._get("playlistItems", params)
            for item in data.get("items", []):
                yield item["contentDetails"]["videoId"]
                seen += 1
                if seen >= max_items:
                    return
            token = data.get("nextPageToken")
            if not token:
                return

    def video_details(self, video_ids: list[str]) -> list[dict]:
        """Title, date, duration and comment count, 50 videos per call."""
        out = []
        for i in range(0, len(video_ids), 50):
            data = self._get("videos", {"part": "snippet,statistics,contentDetails",
                                        "id": ",".join(video_ids[i:i + 50])})
            for item in data.get("items", []):
                out.append({
                    "video_id": item["id"],
                    "title": item["snippet"]["title"],
                    "channel": item["snippet"]["channelTitle"],
                    "channel_id": item["snippet"]["channelId"],
                    "published_at": item["snippet"]["publishedAt"],
                    "duration": item["contentDetails"]["duration"],
                    "comment_count": int(item["statistics"].get("commentCount", 0)),
                    "view_count": int(item["statistics"].get("viewCount", 0)),
                })
        return out

    # ------------------------------------------------------------- comments
    def iter_comments(self, video_id: str, include_replies: bool = True,
                      order: str = "relevance", creator_channel_id: str = "") -> Iterator[dict]:
        """Yield comments of one video without any author field.

        commentThreads returns up to 100 threads per call (1 unit) and, with
        part=replies, up to 5 replies per thread, which is enough for opinions.
        """
        token = None
        part = "snippet,replies" if include_replies else "snippet"
        while True:
            params = {"part": part, "videoId": video_id, "maxResults": 100,
                      "textFormat": "plainText", "order": order}
            if token:
                params["pageToken"] = token
            data = self._get("commentThreads", params)
            for thread in data.get("items", []):
                top = thread["snippet"]["topLevelComment"]
                yield _comment_record(top, video_id, is_reply=False, creator=creator_channel_id,
                                      reply_count=thread["snippet"].get("totalReplyCount", 0))
                if include_replies:
                    for reply in thread.get("replies", {}).get("comments", []):
                        yield _comment_record(reply, video_id, is_reply=True, creator=creator_channel_id,
                                              parent_id=top["id"])
            token = data.get("nextPageToken")
            if not token:
                return

    # -------------------------------------------------------------- logging
    def _log_quota(self, endpoint: str, cost: int) -> None:
        _append_csv(self.log_dir / "quota_log.csv",
                    ["timestamp_utc", "endpoint", "units", "units_total_this_run"],
                    [_now(), endpoint, cost, self.units_used])

    def _log_error(self, endpoint: str, params: dict, status: int, reason: str, message: str) -> None:
        safe = {k: v for k, v in params.items() if k != "key"}  # never log the key
        _append_csv(self.log_dir / "errors.csv",
                    ["timestamp_utc", "endpoint", "params", "status", "reason", "message"],
                    [_now(), endpoint, safe, status, reason, message[:300]])


# ---------------------------------------------------------------- helpers
def _channel_record(item: dict) -> dict:
    return {
        "channel_id": item["id"],
        "channel_title": item["snippet"]["title"],
        "channel_country": item["snippet"].get("country", ""),
        "subscribers": int(item.get("statistics", {}).get("subscriberCount", 0) or 0),
        "uploads_playlist": item["contentDetails"]["relatedPlaylists"]["uploads"],
    }


def _comment_record(item: dict, video_id: str, is_reply: bool, creator: str = "",
                    reply_count: int = 0, parent_id: str = "") -> dict:
    s = item["snippet"]
    author_id = (s.get("authorChannelId") or {}).get("value", "")
    # Deliberately no authorDisplayName, authorChannelId or profile image. The
    # author ID is only compared with the video's channel and then dropped, so
    # replies written by the reviewer can be excluded from customer opinions.
    return {
        "is_creator": bool(creator) and author_id == creator,
        "comment_id": item["id"],
        "video_id": video_id,
        "text": s.get("textOriginal") or s.get("textDisplay", ""),
        "published_at": s.get("publishedAt", ""),
        "like_count": int(s.get("likeCount", 0)),
        "reply_count": int(reply_count),
        "is_reply": is_reply,
        "parent_id": parent_id,
    }


def _error_details(resp: requests.Response) -> tuple[str, str]:
    try:
        err = resp.json()["error"]
        reason = err.get("errors", [{}])[0].get("reason", "") or err.get("status", "")
        return reason, err.get("message", "")
    except Exception:
        return "", resp.text[:300]


def _append_csv(path: Path, header: list[str], row: list) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(header)
        w.writerow(row)


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
