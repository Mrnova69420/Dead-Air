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

MAX_UNITS_PER_RUN = 2200
MAX_SEARCH_CALLS_PER_RUN = 12
QUOTA_EXHAUSTED = False
UNITS_USED = 0
SEARCH_CALLS_USED = 0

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

MONGOLIAN_TOPICS = [
    "монгол подкаст бүтэн дугаар",
    "ярилцлага бүтэн дугаар",
    "чөлөөт яриа подкаст",
    "сонирхолтой яриа подкаст",
    "монгол комеди подкаст",
    "монгол залуус ярилцлага",
    "монгол бизнес подкаст",
    "стартап технологи монгол",
    "хөрөнгө оруулалт монгол",
    "монгол реппер ярилцлага",
    "уран бүтээлч ярилцлага",
    "монгол кино урлаг",
    "гэмт хэрэг нууцлаг монгол",
    "сэтгэл зүй монгол подкаст",
    "шинжлэх ухаан монгол",
    "нийгэм улс төр монгол",
    "монгол бөх ярилцлага",
    "монгол спорт подкаст",
    "улаанбаатар подкаст",
    "шинэ дугаар подкаст монгол",
    "юу байна подкаст",
    "бидний тухай подкаст",
]

BLOCKED_COUNTRIES = {"RU", "KZ", "KG", "UA", "BY", "UZ", "TJ"}

# --- 5-Layer Mongolian vs. Russian/CIS Linguistic Classifier ---
MN_EXCLUSIVE_CHARS = re.compile(r"[ӨөҮү]")
KAZAKH_EXCLUSIVE_CHARS = re.compile(r"[ӘәҒғҚқҢңҰұҺһІі]")
RUSSIAN_HEAVY_CHARS = re.compile(r"[ЩщЪъ]|\b[Ээ](?:то|тот|та|ти|тим|тих|фир|коном|ксперт|пох|тап)")

MN_DIPHTHONGS_LONG = re.compile(
    r"(?:өө|үү|ай|эй|ой|уй|үй|аа|ээ|ии|оо|уу)(?=[бвгджзклмнпрстфхцчш])",
    re.IGNORECASE,
)

MN_CORE_WORDS = re.compile(
    r"(?:^|[^а-яөүёa-z])("
    r"байна|байгаа|байсан|байх|байлаа|бол|болно|болсон|болох|нь|юм|шүү|дээ|даа|дөө|дүү|"
    r"гэж|гээд|гэдэг|гэнэ|тэгээд|тэгэхээр|ингээд|яагаад|хэрхэн|яаж|юу|хэн|хаана|хэзээ|аль|хэд|ямар|"
    r"тухай|талаар|хооронд|дээр|доор|өмнө|дараа|хамт|эсрэг|төлөө|учир|болохоор|харин|гэхдээ|болон|эсвэл|"
    r"бас|мөн|бүр|маш|их|бага|сайн|муу|шинэ|хуучин|анх|сүүлд|одоо|маргааш|өчигдөр|өнөөдөр|"
    r"бид|бидний|миний|чиний|таны|тэд|энэ|тэр|өөрийн|бүх|бүгд|хүн|хүмүүс|залуус|найз|амьдрал|ажил|"
    r"мөнгө|цаг|өдөр|жил|улс|орон|газар|хот|аймаг|сум|сургууль|оюутан|багш|ном|дуу|хөгжим|кино|"
    r"тоглоом|түүх|соёл|урлаг|бөх|хоол|машин|зам|мэдээ|яриа|ярилцлага|дугаар|анги|хэсэг|бичлэг|"
    r"суваг|үзэгч|сонсогч|зочин|хөтлөгч|монгол|монголын|улаанбаатар|нийслэл|сэтгэл|нийгэм|хурал"
    r")(?=$|[^а-яөүёa-z])",
    re.IGNORECASE,
)

MN_SUFFIXES = re.compile(
    r"[а-яөүё]{2,}(?:тай|тэй|той|гүй|ийн|аас|ээс|оос|өөс|руу|рүү|луу|лүү|сан|сэн|сон|сөн|даг|дэг|дог|дөг|лаа|лээ|лоо|лөө|чих|жээ|чээ)(?=$|[^а-яөүё])",
    re.IGNORECASE,
)

MN_ROMANIZED = re.compile(
    r"\b(?:yu\s+baina|sain\s+bainuu|baina\s+uu|tuhai|dugaar|yriltslaga|mongolchuud|ulaanbaatar|zaluus|amidral|hugjim|bidnii|minii|tanii)\b",
    re.IGNORECASE,
)

MN_META_ANCHORS = re.compile(r"(?:\+976\b|\.mn(?:/|\b|\s))", re.IGNORECASE)

RU_STOPWORDS = re.compile(
    r"(?:^|[^а-яё])("
    r"что|как|это|для|при|без|про|или|если|когда|почему|зачем|кто|где|здесь|очень|только|можно|"
    r"нужно|надо|будет|было|есть|нет|все|всё|ещё|уже|после|через|между|против|выпуск|серия|обзор|"
    r"часть|сегодня|люди|мира|жизнь|время|деньги|россии|россия|москва|интервью|подкаст|канал|"
    r"потому|который|которая|которые|свой|свои|наш|наши|ваш|ваши|также|даже|лишь|ведь|раз|два"
    r")(?=$|[^а-яё])",
    re.IGNORECASE,
)

RU_SUFFIXES = re.compile(
    r"[а-яё]{3,}(?:ться|ость|ение|ание|тель|ский|ская|ское|ские|ому|ему|ими|ыми|ого|его|ые|ой|ый|ая|ое)(?=$|[^а-яё])",
    re.IGNORECASE,
)


def score_language(text: str, country: str = "") -> tuple[int, int]:
    """Returns (mn_score, foreign_score) using 5-layer linguistic & metadata analysis."""
    if country in BLOCKED_COUNTRIES:
        return 0, 100

    t = text or ""
    mn_score = 15 if country == "MN" else 0
    foreign_score = 0

    # 1. Exclusive characters
    mn_score += len(MN_EXCLUSIVE_CHARS.findall(t)) * 5
    foreign_score += len(KAZAKH_EXCLUSIVE_CHARS.findall(t)) * 12
    foreign_score += len(RUSSIAN_HEAVY_CHARS.findall(t)) * 6

    # 2. Core vocabulary & function words
    mn_score += len(MN_CORE_WORDS.findall(t)) * 4
    foreign_score += len(RU_STOPWORDS.findall(t)) * 4

    # 3. Agglutinative vs Fusional morphology & diphthongs
    mn_score += len(MN_SUFFIXES.findall(t)) * 3
    mn_score += len(MN_DIPHTHONGS_LONG.findall(t)) * 1
    foreign_score += len(RU_SUFFIXES.findall(t)) * 3

    # 4. Romanized Mongolian & +976 / .mn metadata anchors
    mn_score += len(MN_ROMANIZED.findall(t)) * 5
    mn_score += len(MN_META_ANCHORS.findall(t)) * 6

    return mn_score, foreign_score


def is_authentic_mongolian(text: str, country: str = "") -> bool:
    mn_s, for_s = score_language(text, country)
    if country == "MN" and for_s <= mn_s:
        return True
    return mn_s >= 4 and mn_s > (for_s * 2)


def yt_get(endpoint: str, params: dict, unit_cost: int = 1) -> dict | None:
    global UNITS_USED, SEARCH_CALLS_USED, QUOTA_EXHAUSTED

    if QUOTA_EXHAUSTED or (UNITS_USED + unit_cost) > MAX_UNITS_PER_RUN:
        return None
    if endpoint == "search" and SEARCH_CALLS_USED >= MAX_SEARCH_CALLS_PER_RUN:
        return None

    try:
        resp = requests.get(f"{BASE_URL}/{endpoint}", params=params, timeout=15)
        UNITS_USED += unit_cost
        if endpoint == "search":
            SEARCH_CALLS_USED += 1

        if resp.status_code == 200:
            return resp.json()

        if resp.status_code in (403, 429):
            err_text = resp.text.lower()
            if "quota" in err_text or "ratelimit" in err_text or resp.status_code == 429:
                print(f"[Quota] Daily YouTube quota reached at ~{UNITS_USED} run units. Saving progress...")
                QUOTA_EXHAUSTED = True
                return None

        print(f"[Warn] {endpoint} returned HTTP {resp.status_code}")
        return None
    except requests.RequestException as e:
        print(f"[Warn] Network error on {endpoint}: {e}")
        return None


def load_channels() -> dict:
    if os.path.exists(CHANNELS_DB):
        with open(CHANNELS_DB, "r", encoding="utf-8") as f:
            return json.load(f)
    return {cid: {"source": "starter", "last_indexed": None} for cid in STARTER_CHANNELS}


def save_channels(channels: dict):
    with open(CHANNELS_DB, "w", encoding="utf-8") as f:
        json.dump(channels, f, indent=2, ensure_ascii=False)


def discover_new_channels(api_key: str, known: dict, queries_per_run: int = 6) -> dict:
    chosen_queries = random.sample(TOPIC_POOL, min(queries_per_run, len(TOPIC_POOL)))
    for q in chosen_queries:
        if QUOTA_EXHAUSTED or (UNITS_USED + 100) > MAX_UNITS_PER_RUN or SEARCH_CALLS_USED >= MAX_SEARCH_CALLS_PER_RUN:
            break
        print(f"[Discover Global] '{q}' (units: {UNITS_USED}/{MAX_UNITS_PER_RUN})")
        data = yt_get(
            "search",
            {
                "part": "snippet",
                "q": q,
                "type": "video",
                "videoDuration": "long",
                "maxResults": 50,
                "order": "relevance",
                "key": api_key,
            },
            unit_cost=100,
        )
        if not data:
            break
        for item in data.get("items", []):
            cid = item.get("snippet", {}).get("channelId")
            if cid and cid not in known:
                known[cid] = {"source": f"topic:{q}", "last_indexed": None}
        time.sleep(0.15)
    return known


def discover_mongolian_channels(api_key: str, known: dict, queries_per_run: int = 5) -> dict:
    chosen_queries = random.sample(MONGOLIAN_TOPICS, min(queries_per_run, len(MONGOLIAN_TOPICS)))
    for mq in chosen_queries:
        if QUOTA_EXHAUSTED or (UNITS_USED + 100) > MAX_UNITS_PER_RUN or SEARCH_CALLS_USED >= MAX_SEARCH_CALLS_PER_RUN:
            break
        print(f"[Discover MN] '{mq}' (units: {UNITS_USED}/{MAX_UNITS_PER_RUN})")
        data = yt_get(
            "search",
            {
                "part": "snippet",
                "q": mq,
                "type": "video",
                "videoDuration": "long",
                "regionCode": "MN",
                "relevanceLanguage": "mn",
                "maxResults": 50,
                "order": "relevance",
                "key": api_key,
            },
            unit_cost=100,
        )
        if not data:
            break
        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            cid = snippet.get("channelId")
            sample_text = f"{snippet.get('title', '')} {snippet.get('channelTitle', '')} {snippet.get('description', '')}"
            if cid and cid not in known and is_authentic_mongolian(sample_text):
                known[cid] = {"source": f"mn:{mq}", "last_indexed": None}
        time.sleep(0.15)
    return known


def snowball_channels(descriptions: list[str], api_key: str, known: dict) -> dict:
    uc_ids = set()
    handles = set()
    for desc in descriptions:
        uc_ids.update(re.findall(r"youtube\.com/channel/(UC[a-zA-Z0-9_-]{22})", desc))
        handles.update(re.findall(r"youtube\.com/@([a-zA-Z0-9_.-]{3,30})", desc))

    for cid in uc_ids:
        if cid not in known:
            known[cid] = {"source": "snowball:id", "last_indexed": None}

    for handle in list(handles)[:25]:
        if QUOTA_EXHAUSTED or (UNITS_USED + 1) > MAX_UNITS_PER_RUN:
            break
        data = yt_get("channels", {"part": "id", "forHandle": handle, "key": api_key}, unit_cost=1)
        if data:
            items = data.get("items", [])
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
        if QUOTA_EXHAUSTED or (UNITS_USED + 1) > MAX_UNITS_PER_RUN:
            break
        batch = channel_ids[i : i + 50]
        data = yt_get(
            "channels",
            {"part": "snippet,statistics", "id": ",".join(batch), "key": api_key},
            unit_cost=1,
        )
        if not data:
            continue
        for item in data.get("items", []):
            cid = item["id"]
            snippet = item.get("snippet", {})
            subs = int(item.get("statistics", {}).get("subscriberCount", 0))
            if subs > 8_000_000:
                continue
            thumbs = snippet.get("thumbnails", {})
            avatar = thumbs.get("default", {}).get("url", "")
            meta[cid] = {
                "channel_id": cid,
                "channel_title": snippet.get("title", "Unknown"),
                "channel_country": snippet.get("country", ""),
                "channel_subs": subs,
                "channel_avatar": avatar,
                "uulf_playlist": "UULF" + cid[2:],
            }
    return meta


def fetch_playlist_ids(playlist_id: str, api_key: str, max_items: int = 250) -> list[str]:
    vids = []
    token = None
    while len(vids) < max_items:
        if QUOTA_EXHAUSTED or (UNITS_USED + 1) > MAX_UNITS_PER_RUN:
            break
        params = {"part": "contentDetails", "playlistId": playlist_id, "maxResults": 50, "key": api_key}
        if token:
            params["pageToken"] = token
        data = yt_get("playlistItems", params, unit_cost=1)
        if not data:
            break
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
    if not vids and not QUOTA_EXHAUSTED:
        vids = fetch_playlist_ids("UU" + meta["channel_id"][2:], api_key, max_items=200)

    rows = []
    descriptions = []

    for i in range(0, len(vids), 50):
        if QUOTA_EXHAUSTED or (UNITS_USED + 1) > MAX_UNITS_PER_RUN:
            break
        batch = vids[i : i + 50]
        data = yt_get(
            "videos",
            {"part": "snippet,statistics,contentDetails", "id": ",".join(batch), "key": api_key},
            unit_cost=1,
        )
        if not data:
            continue
        for item in data.get("items", []):
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            dur_min = parse_minutes(item.get("contentDetails", {}).get("duration", "PT0S"))
            views = int(stats.get("viewCount", 0))
            likes = int(stats.get("likeCount", 0))
            comments = int(stats.get("commentCount", 0))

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
                    "channel_country": meta.get("channel_country", ""),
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

    prior_views = 2000.0
    prior_like_rate = 0.032
    smoothed_like_rate = (df["likes"] + prior_views * prior_like_rate) / (df["views"] + prior_views)
    df["like_ratio"] = (smoothed_like_rate * 100).round(2)

    comment_per_k = ((df["comments"] / df["views"]) * 1000).clip(0, 15.0)
    raw_outlier = df["views"] / median_views
    df["outlier_ratio"] = raw_outlier.round(2)
    outlier_boost = np.log1p(raw_outlier.clip(0.5, 25.0))
    underdog_bonus = np.where(df["views"] < 350_000, 1.25, 1.0)

    df["gem_score"] = (
        ((df["like_ratio"] ** 1.35) + (comment_per_k * 0.4)) * outlier_boost * underdog_bonus
    ).round(2)

    df.drop(columns=["published_dt"], inplace=True)
    return df, descriptions


def purge_non_mongolian_leaks(df: pd.DataFrame, known: dict) -> pd.DataFrame:
    """Purges leaked Russian/CIS channels discovered via mn: queries using channel-level consensus."""
    if df.empty:
        return df

    mn_discovered_cids = {c for c, v in known.items() if str(v.get("source", "")).startswith("mn:")}
    if "channel_country" in df.columns:
        df = df[~df["channel_country"].isin(BLOCKED_COUNTRIES)].copy()

    if mn_discovered_cids:
        text_blob = (
            df["title"].fillna("")
            + " "
            + df["channel_title"].fillna("")
            + " "
            + df["pitch"].fillna("")
        )
        scores = [score_language(t, c) for t, c in zip(text_blob, df.get("channel_country", pd.Series("", index=df.index)).fillna(""))]
        df["_mn_s"] = [s[0] for s in scores]
        df["_for_s"] = [s[1] for s in scores]

        ch_stats = df.groupby("channel_id")[["_mn_s", "_for_s"]].sum()
        valid_mn_cids = set(ch_stats[(ch_stats["_mn_s"] >= 6) & (ch_stats["_mn_s"] > ch_stats["_for_s"] * 2.5)].index)

        drop_mask = df["channel_id"].isin(mn_discovered_cids) & ~df["channel_id"].isin(valid_mn_cids)
        if drop_mask.any():
            print(f"[Purge] Removed {int(drop_mask.sum())} leaked non-Mongolian videos.")
            df = df[~drop_mask].copy()

        df.drop(columns=["_mn_s", "_for_s"], inplace=True)

    return df


def run_harvest(channels_per_run: int = 100):
    if not YOUTUBE_API_KEY:
        raise SystemExit("Set YOUTUBE_API_KEY first.")

    known = load_channels()
    known = discover_new_channels(YOUTUBE_API_KEY, known, queries_per_run=6)
    known = discover_mongolian_channels(YOUTUBE_API_KEY, known, queries_per_run=5)

    unindexed_mn = [c for c, v in known.items() if not v.get("last_indexed") and str(v.get("source", "")).startswith("mn:")]
    unindexed_other = [c for c, v in known.items() if not v.get("last_indexed") and c not in unindexed_mn]
    oldest = sorted(
        [c for c, v in known.items() if v.get("last_indexed")],
        key=lambda c: known[c]["last_indexed"],
    )
    batch_cids = (unindexed_mn + unindexed_other + oldest)[:channels_per_run]

    metas = fetch_channel_batch(batch_cids, YOUTUBE_API_KEY)
    frames = []
    all_descs = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for cid in batch_cids:
        if QUOTA_EXHAUSTED or (UNITS_USED + 5) > MAX_UNITS_PER_RUN:
            print(f"[Budget] Reached safe per-run cap ({UNITS_USED}/{MAX_UNITS_PER_RUN} units). Wrapping up.")
            break
        known[cid]["last_indexed"] = now_iso
        if cid not in metas:
            continue

        if str(known[cid].get("source", "")).startswith("mn:"):
            if metas[cid].get("channel_country") in BLOCKED_COUNTRIES:
                print(f"[Skip CIS/RU] {metas[cid]['channel_title']}")
                continue

        print(f"[Harvest] {metas[cid]['channel_title']} ({metas[cid]['channel_subs']:,} subs) | Units: {UNITS_USED}")
        df_ch, descs = harvest_channel_videos(metas[cid], YOUTUBE_API_KEY)
        all_descs.extend(descs)
        if not df_ch.empty:
            frames.append(df_ch)
        time.sleep(0.12)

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

        combined = purge_non_mongolian_leaks(combined, known)
        combined = combined.sort_values("gem_score", ascending=False).reset_index(drop=True)
        combined.to_parquet(EPISODES_DB, index=False, compression="zstd")
        print(
            f"\n[Done] Spent ~{UNITS_USED} quota units. Vault now has {len(combined):,} videos across "
            f"{combined['channel_id'].nunique():,} channels ({len(known):,} total channels discovered)."
        )
    elif os.path.exists(EPISODES_DB):
        existing = pd.read_parquet(EPISODES_DB)
        cleaned = purge_non_mongolian_leaks(existing, known)
        if len(cleaned) != len(existing):
            cleaned.to_parquet(EPISODES_DB, index=False, compression="zstd")
        print(f"\n[Done] No new videos harvested this cycle (Units spent: ~{UNITS_USED}).")


if __name__ == "__main__":
    run_harvest(channels_per_run=100)
