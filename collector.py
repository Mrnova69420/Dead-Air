import os
import time
import isodate
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
BASE_URL = "https://www.googleapis.com/youtube/v3"


def parse_duration_minutes(iso_duration: str) -> float:
    try:
        td = isodate.parse_duration(iso_duration)
        return round(td.total_seconds() / 60.0, 1)
    except Exception:
        return 0.0


def fetch_channel_info(channel_ids: list[str], api_key: str) -> dict:
    """Costs 1 quota unit per 50 channels."""
    info = {}
    for i in range(0, len(channel_ids), 50):
        batch = channel_ids[i : i + 50]
        resp = requests.get(
            f"{BASE_URL}/channels",
            params={
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(batch),
                "key": api_key,
            },
            timeout=15,
        )
        resp.raise_for_status()
        for item in resp.json().get("items", []):
            cid = item["id"]
            stats = item.get("statistics", {})
            snippet = item.get("snippet", {})
            uploads_playlist = (
                item.get("contentDetails", {})
                .get("relatedPlaylists", {})
                .get("uploads", "UU" + cid[2:])
            )
            info[cid] = {
                "channel_id": cid,
                "channel_title": snippet.get("title", "Unknown"),
                "channel_subs": int(stats.get("subscriberCount", 0)),
                "uploads_playlist": uploads_playlist,
            }
    return info


def fetch_playlist_video_ids(playlist_id: str, api_key: str, max_videos: int = 200) -> list[str]:
    """Costs 1 quota unit per 50 videos."""
    video_ids = []
    next_page = None
    while len(video_ids) < max_videos:
        params = {
            "part": "contentDetails",
            "playlistId": playlist_id,
            "maxResults": 50,
            "key": api_key,
        }
        if next_page:
            params["pageToken"] = next_page
        resp = requests.get(f"{BASE_URL}/playlistItems", params=params, timeout=15)
        if resp.status_code != 200:
            break
        data = resp.json()
        for item in data.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                video_ids.append(vid)
        next_page = data.get("nextPageToken")
        if not next_page:
            break
    return video_ids[:max_videos]


def fetch_video_details(video_ids: list[str], api_key: str) -> list[dict]:
    """Costs 1 quota unit per 50 videos."""
    videos = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        resp = requests.get(
            f"{BASE_URL}/videos",
            params={
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(batch),
                "key": api_key,
            },
            timeout=15,
        )
        resp.raise_for_status()
        for item in resp.json().get("items", []):
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            content = item.get("contentDetails", {})
            duration_min = parse_duration_minutes(content.get("duration", "PT0S"))

            # Filter out YouTube Shorts (< 3.5 mins) to focus on real episodes
            if duration_min < 3.5:
                continue

            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))
            if views < 200:
                continue

            desc = snippet.get("description", "").strip()
            clean_pitch = " ".join(desc.split())[:220]
            if len(desc) > 220:
                clean_pitch += "..."

            videos.append(
                {
                    "video_id": item["id"],
                    "channel_id": snippet.get("channelId"),
                    "title": snippet.get("title", "Untitled"),
                    "published_at": snippet.get("publishedAt"),
                    "duration_min": duration_min,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "like_ratio": round((likes / views) * 100, 2) if views > 0 else 0.0,
                    "tags": ", ".join(snippet.get("tags", [])[:6]),
                    "pitch": clean_pitch,
                    "url": f"https://www.youtube.com/watch?v={item['id']}",
                }
            )
    return videos


def score_channel_videos(df_ch: pd.DataFrame, channel_meta: dict) -> pd.DataFrame:
    """Computes channel baselines, dormancy, and contrarian outlier scores."""
    if df_ch.empty:
        return df_ch

    df_ch = df_ch.copy()
    df_ch["published_dt"] = pd.to_datetime(df_ch["published_at"], utc=True)
    now = datetime.now(timezone.utc)

    latest_upload = df_ch["published_dt"].max()
    days_silent = int((now - latest_upload).days)

    median_views = max(float(df_ch["views"].median()), 100.0)
    median_like_ratio = max(float(df_ch["like_ratio"].median()), 0.5)

    df_ch["channel_title"] = channel_meta["channel_title"]
    df_ch["channel_subs"] = channel_meta["channel_subs"]
    df_ch["channel_median_views"] = int(median_views)
    df_ch["days_channel_silent"] = days_silent
    df_ch["release_year"] = df_ch["published_dt"].dt.year

    # Core contrarian metrics
    df_ch["outlier_ratio"] = (df_ch["views"] / median_views).round(2)
    quality_mult = (df_ch["like_ratio"] / median_like_ratio).clip(0.5, 2.5)
    df_ch["deep_cut_score"] = (df_ch["outlier_ratio"] * quality_mult * 10).round(1)

    return df_ch


def index_channels(channel_ids: list[str], api_key: str, max_videos_per_channel: int = 150) -> pd.DataFrame:
    channels_meta = fetch_channel_info(channel_ids, api_key)
    all_frames = []

    for cid, meta in channels_meta.items():
        print(f"Indexing: {meta['channel_title']} ({cid})...")
        vids = fetch_playlist_video_ids(meta["uploads_playlist"], api_key, max_videos=max_videos_per_channel)
        if not vids:
            continue
        details = fetch_video_details(vids, api_key)
        if not details:
            continue
        df_ch = pd.DataFrame(details)
        scored = score_channel_videos(df_ch, meta)
        all_frames.append(scored)
        time.sleep(0.2)

    if not all_frames:
        return pd.DataFrame()

    result = pd.concat(all_frames, ignore_index=True)
    result.drop(columns=["published_dt"], errors="ignore", inplace=True)
    return result


if __name__ == "__main__":
    if not YOUTUBE_API_KEY:
        raise SystemExit("Set YOUTUBE_API_KEY environment variable first.")

    with open("channels.txt", "r", encoding="utf-8") as f:
        cids = [line.strip() for line in f if line.strip().startswith("UC")]

    df = index_channels(cids, YOUTUBE_API_KEY)
    if not df.empty:
        df.to_parquet("episodes.parquet", index=False)
        print(f"Saved {len(df)} episodes to episodes.parquet")
