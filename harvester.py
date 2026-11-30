import os
import re
import json
import time
import random
import isodate
import requests
import numpy as np
import pandas as pd
from datetime import datetime, timezone

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "")
BASE_URL = "https://www.googleapis.com/youtube/v3"
CHANNELS_DB = "channels.json"
EPISODES_DB = "episodes.parquet"

STARTER_CHANNELS = [
    "UCYO_jab_esuFRV4b17AJtAw",
    "UC2C_jShtL725hvbm1arSV9w",
    "UC6nSFpj9HTCZ5t-N3Rm3-HA",
    "UCsXVk37bltHxD1rDPwtNM8Q",
]

TOPIC_POOL = [
    "video essay",
    "deep dive documentary",
    "engineering breakdown",
    "history documentary full",
    "science explained essay",
    "retrospective analysis",
    "indie podcast full episode",
    "forgotten history",
    "computer science deep dive",
    "investigative documentary",
    "design breakdown essay",
    "space exploration documentary",
    "philosophy video essay",
    "economics explained deep dive",
    "game design retrospective",
    "cinema analysis essay",
    "architecture documentary",
    "psychology deep dive",
    "internet mystery documentary",
    "music theory breakdown",
]


def load_channels() -> dict:
    if os.path.exists(CHANNELS_DB):
        with open(CHANNELS_DB, "r", encoding="utf-8") as f:
            return json.load(f)
    return {cid: {"source": "starter", "last_indexed": None} for cid in STARTER_CHANNELS}


def save_channels(channels: dict):
    with open(CHANNELS_DB, "w", encoding="utf-8") as f:
        json.dump(channels, f, indent=2)


def discover_new_channels(api_key: str, known: dict, queries_per_run: int = 12) -> dict:
    """Rotates through niche topics using search.list to continuously find new creators."""
    chosen_queries = random.sample(TOPIC_POOL, min(queries_per_run, len(TOPIC_POOL)))
    for q in chosen_queries:
        print(f"[Discover] Searching niche: '{q}'")
        resp = requests.get(
            f"{BASE_URL}/search",
            params={
                "part": "snippet",
                "q": q,
                "type": "video",
                "videoDuration": "long",
                "maxResults": 50,
                "order": "relevance",
                "key": api_key,
            },
            timeout=15,
        )
        if resp.status_code != 200:
            print(f"[Discover] Stopped early (HTTP {resp.status_code})")
            break
        for item in resp.json().get("items", []):
            cid = item.get("snippet", {}).get("channelId")
            if cid and cid not in known:
                known[cid] = {"source": f"topic:{q}", "last_indexed": None}
        time.sleep(0.2)
    return known


def snowball_channels(descriptions: list[str], api_key: str, known: dict) -> dict:
    """Extracts guest/collab channels from video descriptions."""
    uc_ids = set()
    handles = set()
    for desc in descriptions:
        uc_ids.update(re.findall(r"youtube\.com/channel/(UC[a-zA-Z0-9_-]{22})", desc))
        handles.update(re.findall(r"youtube\.com/@([a-zA-Z0-9_.-]{3,30})", desc))

    for cid in uc_ids:
        if cid not in known:
            known[cid] = {"source": "snowball:id", "last_indexed": None}

    for handle in list(handles)[:30]:
        resp = requests.get(
            f"{BASE_URL}/channels",
            params={"part": "id", "forHandle": handle, "key": api_key},
            timeout=10,
        )
        if resp.status_code == 200:
            items = resp.json().get("items", [])
            if items and items[0]["id"] not in known:
                known[items[0]["id"]] = {"source": f"snowball:@{handle}", "last_indexed": None}
    return known


def parse_minutes(iso_dur: str) -> float:
    try:
        return round(isodate.parse_duration(iso_dur).total_seconds() / 60.0, 1)
    except Exception:
        return 0.0


def fetch_channel_batch(channel_ids: list[str], api_key: str) -> dict:
    meta = {}
    for i in range(0, len(channel_ids), 50):
        batch = channel_ids[i : i + 50]
        resp = requests.get(
            f"{BASE_URL}/channels",
            params={"part": "snippet,statistics", "id": ",".join(batch), "key": api_key},
            timeout=15,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json().get("items", []):
            cid = item["id"]
            subs = int(item.get("statistics", {}).get("subscriberCount", 0))
            # Exclude mega-corporations/news networks (> 8M subs) to keep gems authentic
            if subs > 8_000_000:
                continue
            thumbs = item.get("snippet", {}).get("thumbnails", {})
            avatar = thumbs.get("default", {}).get("url", "")
            meta[cid] = {
                "channel_id": cid,
                "channel_title": item.get("snippet", {}).get("title", "Unknown"),
                "channel_subs": subs,
                "channel_avatar": avatar,
                "uulf_playlist": "UULF" + cid[2:],
            }
    return meta


def fetch_playlist_ids(playlist_id: str, api_key: str, max_items: int = 250) -> list[str]:
    vids = []
    token = None
    while len(vids) < max_items:
        params = {"part": "contentDetails", "playlistId": playlist_id, "maxResults": 50, "key": api_key}
        if token:
            params["pageToken"] = token
        resp = requests.get(f"{BASE_URL}/playlistItems", params=params, timeout=15)
        if resp.status_code != 200:
            break
        data = resp.json()
        for item in data.get("items", []):
            vid = item.get("contentDetails", {}).get("videoId")
            if vid:
                vids.append(vid)
        token = data.get("nextPageToken")
        if not token:
            break
    return vids[:max_items]


def harvest_channel_videos(meta: dict, api_key: str) -> tuple[pd.DataFrame, list[str]]:
    vids = fetch_playlist_ids(meta["uulf_playlist"], api_key, max_items=250)
    if not vids:
        vids = fetch_playlist_ids("UU" + meta["channel_id"][2:], api_key, max_items=200)

    rows = []
    descriptions = []

    for i in range(0, len(vids), 50):
        batch = vids[i : i + 50]
        resp = requests.get(
            f"{BASE_URL}/videos",
            params={"part": "snippet,statistics,contentDetails", "id": ",".join(batch), "key": api_key},
            timeout=15,
        )
        if resp.status_code != 200:
            continue
        for item in resp.json().get("items", []):
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            dur_min = parse_minutes(item.get("contentDetails", {}).get("duration", "PT0S"))
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))

            # Skip Shorts (< 5 mins) and dead noise (< 1,000 views)
            if dur_min < 5.0 or views < 1_000:
                continue

            desc = snippet.get("description", "")
            descriptions.append(desc)
            clean_pitch = " ".join(desc.split())[:200]
            thumbs = snippet.get("thumbnails", {})
            thumb_url = (
                thumbs.get("high", {}).get("url")
                or thumbs.get("medium", {}).get("url")
                or f"https://i.ytimg.com/vi/{item['id']}/hqdefault.jpg"
            )

            rows.append(
                {
                    "video_id": item["id"],
                    "channel_id": meta["channel_id"],
                    "channel_title": meta["channel_title"],
                    "channel_subs": meta["channel_subs"],
                    "channel_avatar": meta["channel_avatar"],
                    "title": snippet.get("title", "Untitled"),
                    "published_at": snippet.get("publishedAt"),
                    "duration_min": dur_min,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "thumbnail": thumb_url,
                    "tags": ", ".join(snippet.get("tags", [])[:10]),
                    "pitch": clean_pitch,
                }
            )

    if not rows:
        return pd.DataFrame(), descriptions

    df = pd.DataFrame(rows)
    df["published_dt"] = pd.to_datetime(df["published_at"], utc=True)
    now = datetime.now(timezone.utc)

    median_views = max(float(df["views"].median()), 500.0)
    df["channel_median_views"] = int(median_views)
    df["days_channel_silent"] = int((now - df["published_dt"].max()).days)
    df["release_year"] = df["published_dt"].dt.year

    # --- "Actually Good" Bayesian Quality & Underrated Math ---
    # 1. Bayesian smoothed like ratio (prevents tiny videos from artificially hitting 15%)
    prior_views = 2000.0
    prior_like_rate = 0.032  # 3.2% baseline good YouTube video
    smoothed_like_rate = (df["likes"] + prior_views * prior_like_rate) / (df["views"] + prior_views)
    df["like_ratio"] = (smoothed_like_rate * 100).round(2)

    # 2. Discussion depth (comments per 1,000 views), capped to avoid drama/ragebait skew
    comment_per_k = ((df["comments"] / df["views"]) * 1000).clip(0, 15.0)

    # 3. Channel breakout ratio (capped smoothly with log scaling so one viral fluke doesn't drown everything)
    raw_outlier = df["views"] / median_views
    df["outlier_ratio"] = raw_outlier.round(2)
    outlier_boost = np.log1p(raw_outlier.clip(0.5, 25.0))

    # 4. Underdog bonus (rewards great videos under 350K views that haven't gone mainstream)
    underdog_bonus = np.where(df["views"] < 350_000, 1.25, 1.0)

    # Final Gem Score: Quality Reception * Channel Breakout * Underdog Bonus
    df["gem_score"] = (
        ((df["like_ratio"] ** 1.35) + (comment_per_k * 0.4)) * outlier_boost * underdog_bonus
    ).round(2)

    df.drop(columns=["published_dt"], inplace=True)
    return df, descriptions


def run_harvest(channels_per_run: int = 80):
    if not YOUTUBE_API_KEY:
        raise SystemExit("Set YOUTUBE_API_KEY first.")

    known = load_channels()
    known = discover_new_channels(YOUTUBE_API_KEY, known, queries_per_run=10)

    # Prioritize unindexed channels first, then oldest indexed
    unindexed = [c for c, v in known.items() if not v.get("last_indexed")]
    oldest = sorted(
        [c for c, v in known.items() if v.get("last_indexed")],
        key=lambda c: known[c]["last_indexed"],
    )
    batch_cids = (unindexed + oldest)[:channels_per_run]

    metas = fetch_channel_batch(batch_cids, YOUTUBE_API_KEY)
    frames = []
    all_descs = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for cid in batch_cids:
        known[cid]["last_indexed"] = now_iso
        if cid not in metas:
            continue
        print(f"[Harvest] {metas[cid]['channel_title']} ({metas[cid]['channel_subs']:,} subs)")
        df_ch, descs = harvest_channel_videos(metas[cid], YOUTUBE_API_KEY)
        all_descs.extend(descs)
        if not df_ch.empty:
            frames.append(df_ch)
        time.sleep(0.15)

    known = snowball_channels(all_descs, YOUTUBE_API_KEY, known)
    save_channels(known)

    if frames:
        fresh = pd.concat(frames, ignore_index=True)
        if os.path.exists(EPISODES_DB):
            existing = pd.read_parquet(EPISODES_DB)
            combined = pd.concat([existing, fresh], ignore_index=True).drop_duplicates(
                subset=["video_id"], keep="last"
            )
        else:
            combined = fresh

        # Sort by gem_score on disk so Parquet row-group pruning & top-N reads are instant
        combined = combined.sort_values("gem_score", ascending=False).reset_index(drop=True)
        combined.to_parquet(EPISODES_DB, index=False, compression="zstd")
        print(
            f"\n[Done] Vault now contains {len(combined):,} quality long-form videos across "
            f"{combined['channel_id'].nunique():,} channels ({len(known):,} total channels discovered)."
        )


if __name__ == "__main__":
    run_harvest(channels_per_run=80)
