import os
import re
import html
import random
from datetime import datetime, timezone
import duckdb
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

st.set_page_config(
    page_title="Dead Air — Independent Video Discovery",
    page_icon="📻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PARQUET_PATH = "episodes.parquet"

EDITORIAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-base: #0c0d0f;
    --bg-surface: #14161a;
    --bg-elevated: #1c1f24;
    --border-subtle: rgba(255, 255, 255, 0.08);
    --border-strong: rgba(255, 255, 255, 0.16);
    --text-primary: #f2f0ec;
    --text-secondary: #9da3ae;
    --text-muted: #686e7a;
    --accent-amber: #e28743;
    --accent-amber-dim: rgba(226, 135, 67, 0.14);
    --accent-emerald: #34d399;
}

.stApp {
    background-color: var(--bg-base);
    color: var(--text-primary);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer, header, [data-testid="stToolbar"] {
    visibility: hidden !important;
    height: 0 !important;
}

.block-container {
    max-width: 1320px !important;
    padding-top: 1.75rem !important;
    padding-bottom: 4rem !important;
}

.masthead {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1.5rem;
}
.brand-group {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.brand-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.35rem;
    font-weight: 500;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    line-height: 1;
}
.brand-dot {
    color: var(--accent-amber);
}
.on-air-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent-amber);
    background: var(--accent-amber-dim);
    border: 1px solid rgba(226, 135, 67, 0.32);
    padding: 0.25rem 0.6rem;
    border-radius: 999px;
}
.pulse-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent-amber);
    box-shadow: 0 0 8px var(--accent-amber);
}
.masthead-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.74rem;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.9rem;
}
.masthead-meta span strong {
    color: var(--text-primary);
    font-weight: 500;
}

.stTextInput > div > div > input {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-size: 1rem !important;
    padding: 0.78rem 1.1rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.stTextInput > div > div > input:focus {
    border-color: var(--accent-amber) !important;
    box-shadow: 0 0 0 3px rgba(226, 135, 67, 0.16) !important;
}
.stTextInput > div > div > input::placeholder {
    color: var(--text-muted) !important;
}

div[data-testid="stPills"] button {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-secondary) !important;
    border-radius: 999px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.32rem 0.9rem !important;
    transition: all 0.16s ease;
}
div[data-testid="stPills"] button:hover {
    border-color: var(--border-strong) !important;
    color: var(--text-primary) !important;
}
div[data-testid="stPills"] button[aria-pressed="true"] {
    background-color: var(--accent-amber-dim) !important;
    border-color: var(--accent-amber) !important;
    color: var(--accent-amber) !important;
}

.stButton > button, [data-testid="stPopover"] > button {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
}
.stButton > button:hover, [data-testid="stPopover"] > button:hover {
    background-color: var(--bg-elevated) !important;
    border-color: var(--border-strong) !important;
}

.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 1.65rem 0 1rem 0;
}
.section-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.5rem;
    font-weight: 500;
    color: var(--text-primary);
    letter-spacing: -0.015em;
}
.section-sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

.ep-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    overflow: hidden;
    transition: transform 0.2s ease, border-color 0.2s ease;
    margin-bottom: 0.55rem;
}
.ep-card:hover {
    transform: translateY(-2px);
    border-color: var(--border-strong);
}
.ep-thumb-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 16 / 9;
    background: #090a0c;
    overflow: hidden;
}
.ep-thumb-wrap img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    display: block;
}
.ep-duration {
    position: absolute;
    bottom: 8px;
    right: 8px;
    background: rgba(10, 11, 13, 0.88);
    backdrop-filter: blur(6px);
    color: #f3f4f6;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid rgba(255,255,255,0.12);
}
.ep-badge-outlier {
    position: absolute;
    top: 8px;
    left: 8px;
    background: rgba(12, 13, 15, 0.88);
    backdrop-filter: blur(6px);
    color: var(--accent-amber);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid rgba(226, 135, 67, 0.4);
}
.ep-badge-mn {
    position: absolute;
    top: 8px;
    right: 8px;
    background: rgba(12, 13, 15, 0.88);
    backdrop-filter: blur(6px);
    color: #93c5fd;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 6px;
    border: 1px solid rgba(147, 197, 253, 0.35);
}
.ep-body {
    padding: 0.95rem 1rem 1rem 1rem;
}
.ep-channel-row {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.45rem;
}
.ep-avatar {
    width: 20px;
    height: 20px;
    border-radius: 50%;
    object-fit: cover;
    background: #272a30;
    flex-shrink: 0;
}
.ep-channel-name {
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--text-secondary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.ep-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.12rem;
    font-weight: 500;
    line-height: 1.32;
    color: var(--text-primary);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.95rem;
    margin-bottom: 0.45rem;
}
.ep-pitch {
    font-size: 0.8rem;
    line-height: 1.45;
    color: var(--text-muted);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.3rem;
    margin-bottom: 0.75rem;
}
.ep-stats {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-top: 0.65rem;
    border-top: 1px solid var(--border-subtle);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.71rem;
    color: var(--text-secondary);
}
.stat-approval {
    color: var(--accent-emerald);
}

.signal-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 0.75rem;
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin: 0.9rem 0;
}
.signal-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-muted);
}
.signal-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-top: 0.2rem;
}

.guide-box {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    margin-bottom: 0.75rem;
}
.guide-step-num {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent-amber);
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 0.25rem;
}
.guide-step-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.15rem;
    font-weight: 500;
    color: var(--text-primary);
    margin-bottom: 0.3rem;
}
.guide-step-desc {
    font-size: 0.86rem;
    line-height: 1.5;
    color: var(--text-secondary);
}
</style>
"""
st.markdown(EDITORIAL_CSS, unsafe_allow_html=True)

if "watch_queue" not in st.session_state:
    st.session_state.watch_queue = []
if "page_limit" not in st.session_state:
    st.session_state.page_limit = 18
if "active_video_id" not in st.session_state:
    st.session_state.active_video_id = None
if "welcome_dismissed" not in st.session_state:
    st.session_state.welcome_dismissed = False
if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False

QP_KEY_TO_CHANNEL = {
    "Featured": "Featured",
    "science": "Science & Math",
    "history": "Forgotten History",
    "systems": "Systems & Code",
    "cinema": "Cinema & Media",
    "games": "Game Design",
    "space": "Space & Cosmos",
    "podcasts": "Long Podcasts",
}
CHANNEL_TO_QP_KEY = {v: k for k, v in QP_KEY_TO_CHANNEL.items()}

CHANNELS = {
    "Featured": None,
    "Science & Math": ["physics", "math", "biology", "chemistry", "quantum", "science", "experiment", "calculus", "evolution", "шинжлэх ухаан"],
    "Forgotten History": ["history", "ancient", "century", "war", "empire", "civilization", "archaeology", "historical", "dynasty", "түүх"],
    "Systems & Code": ["computer", "software", "engineering", "algorithm", "linux", "hardware", "programming", "architecture", "network", "технологи", "программ"],
    "Cinema & Media": ["film", "cinema", "movie", "director", "editing", "screenplay", "animation", "music", "album", "кино", "урлаг", "хөгжим"],
    "Game Design": ["game", "level design", "nintendo", "rpg", "speedrun", "mechanics", "retrospective", "engine", "тоглоом"],
    "Space & Cosmos": ["space", "nasa", "rocket", "orbit", "telescope", "planet", "astronomy", "apollo", "mars", "сансар"],
    "Long Podcasts": ["podcast", "interview", "conversation", "episode", "discussion", "guest", "подкаст", "ярилцлага", "дугаар"],
}

BLOCKED_COUNTRIES = {"RU", "KZ", "KG", "UA", "BY", "UZ", "TJ"}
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


def classify_mongolian_df(df: pd.DataFrame) -> pd.Series:
    country = df["channel_country"].fillna("").astype(str) if "channel_country" in df.columns else pd.Series("", index=df.index)
    text = (
        df["title"].fillna("") + " " +
        df["channel_title"].fillna("") + " " +
        df["pitch"].fillna("") + " " +
        df["tags"].fillna("")
    )

    blocked = country.isin(BLOCKED_COUNTRIES)
    mn_score = pd.Series(0, index=df.index, dtype="int32")
    for_score = pd.Series(0, index=df.index, dtype="int32")

    mn_score = mn_score + (country == "MN").astype("int32") * 15
    mn_score = mn_score + text.str.count(MN_EXCLUSIVE_CHARS) * 5
    for_score = for_score + text.str.count(KAZAKH_EXCLUSIVE_CHARS) * 12
    for_score = for_score + text.str.count(RUSSIAN_HEAVY_CHARS) * 6

    mn_score = mn_score + text.str.count(MN_CORE_WORDS) * 4
    for_score = for_score + text.str.count(RU_STOPWORDS) * 4

    mn_score = mn_score + text.str.count(MN_SUFFIXES) * 3
    mn_score = mn_score + text.str.count(MN_DIPHTHONGS_LONG) * 1
    for_score = for_score + text.str.count(RU_SUFFIXES) * 3

    mn_score = mn_score + text.str.count(MN_ROMANIZED) * 5
    mn_score = mn_score + text.str.count(MN_META_ANCHORS) * 6

    vid_is_mn = (~blocked) & (
        ((country == "MN") & (for_score <= mn_score)) |
        ((mn_score >= 4) & (mn_score > (for_score * 2)))
    )

    ch_stats = pd.DataFrame({
        "cid": df["channel_id"],
        "is_mn": vid_is_mn.astype("int32"),
        "has_for": (for_score >= 8).astype("int32"),
        "blocked": blocked.astype("int32"),
    }).groupby("cid").agg(
        total=("is_mn", "count"),
        mn_hits=("is_mn", "sum"),
        for_hits=("has_for", "sum"),
        is_blocked=("blocked", "max"),
    )

    mn_channels = set(
        ch_stats[
            (ch_stats["is_blocked"] == 0) &
            (ch_stats["mn_hits"] >= 1) &
            ((ch_stats["mn_hits"] / ch_stats["total"]) >= 0.45) &
            ((ch_stats["for_hits"] / ch_stats["total"]) <= 0.25)
        ].index
    )

    return (~blocked) & (vid_is_mn | df["channel_id"].isin(mn_channels)) & (for_score < 12)


@st.cache_resource
def load_search_engine(file_mtime: float):
    if not os.path.exists(PARQUET_PATH):
        return pd.DataFrame(), None, None

    con = duckdb.connect()
    df = con.execute(f"SELECT * FROM '{PARQUET_PATH}'").df()
    con.close()

    if "channel_country" not in df.columns:
        df["channel_country"] = ""
    df["is_mongolian"] = classify_mongolian_df(df)

    corpus = (
        df["title"].fillna("") + " " +
        df["channel_title"].fillna("") + " " +
        df["tags"].fillna("") + " " +
        df["pitch"].fillna("")
    )
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=12000,
        ngram_range=(1, 2),
        min_df=2,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return df, vectorizer, tfidf_matrix


def format_duration(minutes: float) -> str:
    total_sec = int(round(minutes * 60))
    hrs = total_sec // 3600
    mins = (total_sec % 3600) // 60
    secs = total_sec % 60
    if hrs > 0:
        return f"{hrs}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def format_views(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def format_sync_time(ts: float) -> str:
    if not ts:
        return "LIVE"
    dt = datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.strftime("%b %d, %Y · %H:%M UTC")


def clear_watch_qp():
    if "v" in st.query_params:
        del st.query_params["v"]
    st.session_state.active_video_id = None


def open_screening_room(video_id: str):
    st.session_state.active_video_id = video_id
    st.query_params["v"] = video_id


@st.dialog("Welcome to Dead Air", width="large")
def render_welcome_dialog(total_episodes: int, total_channels: int, mn_episodes: int):
    st.markdown(
        f"""
        <div style="font-family: 'Newsreader', Georgia, serif; font-size: 1.35rem; color: #f2f0ec; line-height: 1.45; margin-bottom: 1rem;">
            YouTube's home feed optimizes for clickbait and algorithmic momentum. <strong>Dead Air</strong> is an independent broadcast archive indexing <strong>{total_episodes:,} long-form episodes</strong> across <strong>{total_channels:,} creators</strong>—including <strong>{mn_episodes:,} Mongolian episodes</strong>.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="guide-box">
                <div class="guide-step-num">01 · Outlier Detection</div>
                <div class="guide-step-title">Spot Breakout Episodes</div>
                <div class="guide-step-desc">Every episode is benchmarked against its creator's median views. Badges like <strong>8.4x breakout</strong> highlight videos that resonated far beyond a channel's usual audience.</div>
            </div>
            <div class="guide-box">
                <div class="guide-step-num">02 · Mongolia Broadcast</div>
                <div class="guide-step-title">Dedicated 🇲🇳 Filter</div>
                <div class="guide-step-desc">Toggle the <strong>🇲🇳 Mongolia</strong> pill to isolate authentic Mongolian podcasts, interviews, and deep dives filtered by a 5-layer linguistic classifier.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="guide-box">
                <div class="guide-step-num">03 · Screening Room & Related</div>
                <div class="guide-step-title">Watch & Chain Discoveries</div>
                <div class="guide-step-desc">Click <strong>Watch</strong> on any card to open the distraction-free player alongside TF-IDF cosine-similar recommendations from independent creators.</div>
            </div>
            <div class="guide-box">
                <div class="guide-step-num">04 · Vault Analytics</div>
                <div class="guide-step-title">Interactive Data Insights</div>
                <div class="guide-step-desc">Click <strong>📊 Analytics</strong> in the toolbar to explore interactive Plotly charts comparing outlier multipliers, runtime approval, and creator distributions.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2, b3 = st.columns([2, 1.5, 1.5])
    with b1:
        if st.button("Start Exploring Archive", type="primary", use_container_width=True, key="welcome_go"):
            st.session_state.welcome_dismissed = True
            st.query_params["onboarded"] = "1"
            st.rerun()
    with b2:
        if st.button("🇲🇳 Browse Mongolia", use_container_width=True, key="welcome_mn"):
            st.session_state.welcome_dismissed = True
            st.query_params["onboarded"] = "1"
            st.query_params["mn"] = "1"
            st.rerun()
    with b3:
        if st.button("🎲 Surprise Tape", use_container_width=True, key="welcome_rand"):
            st.session_state.welcome_dismissed = True
            st.query_params["onboarded"] = "1"
            if not df.empty:
                pick = df.head(250).sample(1).iloc[0]
                open_screening_room(pick["video_id"])
            st.rerun()


@st.dialog("Screening Room", width="large", on_dismiss=clear_watch_qp)
def render_screening_room(video_id: str, full_df: pd.DataFrame, tfidf_mat):
    matches = full_df[full_df["video_id"] == video_id]
    if matches.empty:
        st.warning("Episode not found in vault.")
        return

    row = matches.iloc[0]
    row_idx = matches.index[0]

    st.markdown(
        f"""
        <div style="position:relative;padding-bottom:56.25%;height:0;overflow:hidden;border-radius:12px;border:1px solid rgba(255,255,255,0.12);background:#000;">
            <iframe src="https://www.youtube.com/embed/{html.escape(video_id)}?autoplay=1&rel=0"
                    style="position:absolute;top:0;left:0;width:100%;height:100%;border:0;"
                    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
                    allowfullscreen></iframe>
        </div>
        """,
        unsafe_allow_html=True,
    )

    mn_tag = " · 🇲🇳 MONGOLIA" if row.get("is_mongolian", False) else ""
    st.markdown(
        f"""
        <div style="margin-top:1rem;">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#e28743;text-transform:uppercase;letter-spacing:0.06em;">
                {html.escape(str(row['channel_title']))} · {int(row['channel_subs']):,} subscribers{mn_tag}
            </div>
            <h2 style="font-family:'Newsreader',Georgia,serif;font-weight:500;font-size:1.65rem;margin:0.25rem 0 0.5rem 0;color:#f2f0ec;">
                {html.escape(str(row['title']))}
            </h2>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="signal-strip">
            <div>
                <div class="signal-label">Views / Median</div>
                <div class="signal-val">{format_views(int(row['views']))} / {format_views(int(row['channel_median_views']))}</div>
            </div>
            <div>
                <div class="signal-label">Outlier Multiplier</div>
                <div class="signal-val" style="color:#e28743;">{row['outlier_ratio']:.1f}x channel avg</div>
            </div>
            <div>
                <div class="signal-label">Smoothed Approval</div>
                <div class="signal-val" style="color:#34d399;">{row['like_ratio']:.1f}%</div>
            </div>
            <div>
                <div class="signal-label">Runtime</div>
                <div class="signal-val">{format_duration(row['duration_min'])}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2, a3 = st.columns([1.2, 1.2, 1])
    with a1:
        in_q = video_id in st.session_state.watch_queue
        btn_label = "✓ Saved in Queue" if in_q else "+ Save to Queue"
        if st.button(btn_label, key=f"dlg_q_{video_id}", use_container_width=True):
            if in_q:
                st.session_state.watch_queue.remove(video_id)
            else:
                st.session_state.watch_queue.append(video_id)
            st.rerun()
    with a2:
        st.link_button(
            "Open on YouTube ↗",
            f"https://www.youtube.com/watch?v={video_id}",
            use_container_width=True,
        )
    with a3:
        if st.button("Close Player", key=f"dlg_close_{video_id}", use_container_width=True):
            clear_watch_qp()
            st.rerun()

    if tfidf_mat is not None:
        st.markdown(
            "<div style='font-family:\"Newsreader\",serif;font-size:1.2rem;margin:1.25rem 0 0.65rem 0;color:#f2f0ec;'>More Like This</div>",
            unsafe_allow_html=True,
        )
        sims = linear_kernel(tfidf_mat[row_idx : row_idx + 1], tfidf_mat).flatten()
        top_indices = [i for i in sims.argsort()[::-1] if i != row_idx][:3]
        rel_cols = st.columns(3)
        for idx_pos, sim_idx in enumerate(top_indices):
            rel = full_df.iloc[sim_idx]
            with rel_cols[idx_pos]:
                st.markdown(
                    f"""
                    <div style="background:#14161a;border:1px solid rgba(255,255,255,0.08);border-radius:10px;padding:0.65rem;">
                        <img src="{html.escape(str(rel['thumbnail']))}" style="width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:6px;margin-bottom:0.45rem;" />
                        <div style="font-size:0.72rem;color:#9da3ae;font-weight:600;">{html.escape(str(rel['channel_title']))}</div>
                        <div style="font-family:'Newsreader',serif;font-size:0.95rem;color:#f2f0ec;line-height:1.3;margin:0.2rem 0 0.4rem 0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">
                            {html.escape(str(rel['title']))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Play Tape", key=f"rel_play_{video_id}_{rel['video_id']}", use_container_width=True):
                    open_screening_room(rel["video_id"])
                    st.rerun()


def render_analytics_drawer(view_df: pd.DataFrame, full_df: pd.DataFrame):
    st.markdown(
        """
        <div class="section-header" style="margin-top:0.5rem;">
            <div class="section-title">Vault Analytics & Algorithmic Telemetry</div>
            <div class="section-sub">Interactive Plotly Explorer · Live Dataset</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Episodes", f"{len(view_df):,}", f"of {len(full_df):,} total")
    m2.metric("Median Outlier Ratio", f"{view_df['outlier_ratio'].median():.2f}x", f"Max {view_df['outlier_ratio'].max():.1f}x")
    m3.metric("Avg Bayesian Approval", f"{view_df['like_ratio'].mean():.2f}%", "Prior-smoothed")
    m4.metric("Median Runtime", f"{view_df['duration_min'].median():.0f} min", f"{int(full_df['is_mongolian'].sum()):,} MN episodes")

    sample_df = view_df.head(800).copy()
    sample_df["Segment"] = np.where(sample_df["is_mongolian"], "🇲🇳 Mongolia", "🌐 Global")

    c_left, c_right = st.columns(2)
    with c_left:
        fig_scatter = px.scatter(
            sample_df,
            x="channel_median_views",
            y="views",
            color="Segment",
            size="gem_score",
            hover_name="title",
            hover_data={"channel_title": True, "outlier_ratio": ":.1f", "like_ratio": ":.1f", "gem_score": ":.1f"},
            log_x=True,
            log_y=True,
            color_discrete_map={"🇲🇳 Mongolia": "#60a5fa", "🌐 Global": "#e28743"},
            title="Outlier Breakout Detection (Views vs. Channel Baseline)",
            labels={"channel_median_views": "Channel Median Views (log)", "views": "Episode Views (log)"},
        )
        fig_scatter.update_layout(
            paper_bgcolor="#14161a",
            plot_bgcolor="#0c0d0f",
            font_color="#f2f0ec",
            margin=dict(l=20, r=20, t=45, b=20),
            height=360,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_scatter, use_container_width=True, theme=None)

    with c_right:
        fig_hist = px.histogram(
            sample_df,
            x="duration_min",
            y="like_ratio",
            histfunc="avg",
            color="Segment",
            barmode="group",
            nbins=20,
            color_discrete_map={"🇲🇳 Mongolia": "#60a5fa", "🌐 Global": "#34d399"},
            title="Average Bayesian Approval (%) by Episode Runtime",
            labels={"duration_min": "Duration (Minutes)", "like_ratio": "Avg Approval (%)"},
        )
        fig_hist.update_layout(
            paper_bgcolor="#14161a",
            plot_bgcolor="#0c0d0f",
            font_color="#f2f0ec",
            margin=dict(l=20, r=20, t=45, b=20),
            height=360,
            yaxis_title="Avg Bayesian Approval (%)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_hist, use_container_width=True, theme=None)

    top_creators = (
        view_df.groupby(["channel_title", "is_mongolian"], as_index=False)
        .agg(
            episodes=("video_id", "count"),
            avg_gem=("gem_score", "mean"),
            max_outlier=("outlier_ratio", "max"),
        )
        .sort_values("avg_gem", ascending=False)
        .head(12)
    )
    top_creators["Label"] = np.where(
        top_creators["is_mongolian"],
        "🇲🇳 " + top_creators["channel_title"],
        top_creators["channel_title"],
    )
    fig_bar = px.bar(
        top_creators.iloc[::-1],
        x="avg_gem",
        y="Label",
        orientation="h",
        color="max_outlier",
        color_continuous_scale="YlOrRd",
        hover_data={"episodes": True, "max_outlier": ":.1f", "avg_gem": ":.1f"},
        title="Top 12 Independent Creators in Current View (Ranked by Mean Gem Score)",
        labels={"avg_gem": "Mean Gem Score", "Label": "", "max_outlier": "Peak Outlier (x)"},
    )
    fig_bar.update_layout(
        paper_bgcolor="#14161a",
        plot_bgcolor="#0c0d0f",
        font_color="#f2f0ec",
        margin=dict(l=20, r=20, t=45, b=20),
        height=380,
    )
    st.plotly_chart(fig_bar, use_container_width=True, theme=None)


parquet_mtime = os.path.getmtime(PARQUET_PATH) if os.path.exists(PARQUET_PATH) else 0.0
df, vectorizer, tfidf_matrix = load_search_engine(parquet_mtime)

if df.empty:
    st.markdown(
        """
        <div class="masthead">
            <div class="brand-group">
                <div class="brand-title">Dead Air<span class="brand-dot">.</span></div>
                <div class="on-air-pill"><span class="pulse-dot"></span>STANDBY</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info("The archive vault (`episodes.parquet`) is currently empty. Run `python harvester.py` to populate your first batch of independent episodes.")
    st.stop()

qp_v = st.query_params.get("v", None)
if qp_v and not st.session_state.active_video_id:
    st.session_state.active_video_id = qp_v

total_episodes = len(df)
total_channels = df["channel_id"].nunique()
mn_episodes = int(df["is_mongolian"].sum())
sync_label = format_sync_time(parquet_mtime)

st.markdown(
    f"""
    <div class="masthead">
        <div class="brand-group">
            <div class="brand-title">Dead Air<span class="brand-dot">.</span></div>
            <div class="on-air-pill"><span class="pulse-dot"></span>ON AIR</div>
        </div>
        <div class="masthead-meta">
            <span><strong>{total_episodes:,}</strong> TAPES ARCHIVED</span>
            <span>·</span>
            <span><strong>{total_channels:,}</strong> INDEPENDENT CREATORS</span>
            <span>·</span>
            <span>SYNCED <strong>{sync_label}</strong></span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

qp_query = st.query_params.get("q", "")
qp_ch_key = st.query_params.get("ch", "Featured")
default_channel = QP_KEY_TO_CHANNEL.get(qp_ch_key, "Featured")
qp_mn_active = st.query_params.get("mn", "0") == "1"

ctrl_search, ctrl_mn, ctrl_filters, ctrl_analytics, ctrl_random, ctrl_queue, ctrl_help = st.columns([3.8, 1.35, 1.05, 1.25, 1.15, 1.1, 0.85])

with ctrl_search:
    search_query = st.text_input(
        "Search the archive",
        value=qp_query,
        placeholder="Search essays, forgotten history, architecture, cinema, Mongolian podcasts...",
        label_visibility="collapsed",
        key="main_search_input",
    )

with ctrl_mn:
    mn_label = f"🇲🇳 Mongolia ({mn_episodes})" if not qp_mn_active else "🇲🇳 Mongolia ✓"
    if st.button(mn_label, use_container_width=True, key="btn_mn_toggle"):
        if qp_mn_active:
            if "mn" in st.query_params:
                del st.query_params["mn"]
        else:
            st.query_params["mn"] = "1"
        st.session_state.page_limit = 18
        st.rerun()

with ctrl_filters:
    with st.popover("Filters", use_container_width=True):
        sort_by = st.selectbox(
            "Sort episodes by",
            ["Gem Score", "Breakout Multiplier", "Highest Approval", "Newest First", "Longest Runtime"],
            index=0,
        )
        duration_band = st.radio(
            "Runtime",
            ["All Lengths", "Short Essay (5–20m)", "Feature (20–60m)", "Deep Dive (60m+)"],
            index=0,
        )
        channel_size = st.radio(
            "Creator Size",
            ["All Creators", "Micro (<50K subs)", "Mid-Size (50K–500K)"],
            index=0,
        )
        outlier_only = st.toggle("Breakout Outliers Only (≥2.5x)", value=False)

with ctrl_analytics:
    analytics_label = "📊 Analytics ✓" if st.session_state.show_analytics else "📊 Analytics"
    if st.button(analytics_label, use_container_width=True, key="btn_analytics_toggle"):
        st.session_state.show_analytics = not st.session_state.show_analytics
        st.rerun()

with ctrl_random:
    if st.button("Random Tape", use_container_width=True, key="btn_random_tape"):
        pool = df[df["is_mongolian"]] if qp_mn_active and mn_episodes > 0 else df
        pick = pool.head(250).sample(1).iloc[0]
        open_screening_room(pick["video_id"])
        st.rerun()

with ctrl_queue:
    q_count = len(st.session_state.watch_queue)
    with st.popover(f"Queue ({q_count})", use_container_width=True):
        if q_count == 0:
            st.caption("Your screening queue is empty. Click **+ Save** on any card to build a watchlist.")
        else:
            for q_vid in list(st.session_state.watch_queue):
                q_row = df[df["video_id"] == q_vid]
                if q_row.empty:
                    continue
                qr = q_row.iloc[0]
                qc1, qc2 = st.columns([4, 1])
                with qc1:
                    if st.button(f"▶ {qr['title'][:42]}...", key=f"q_play_{q_vid}", use_container_width=True):
                        open_screening_room(q_vid)
                        st.rerun()
                with qc2:
                    if st.button("✕", key=f"q_rm_{q_vid}"):
                        st.session_state.watch_queue.remove(q_vid)
                        st.rerun()
            if st.button("Clear Queue", use_container_width=True):
                st.session_state.watch_queue = []
                st.rerun()

with ctrl_help:
    if st.button("? Guide", use_container_width=True, key="btn_open_guide"):
        st.session_state.welcome_dismissed = False
        if "onboarded" in st.query_params:
            del st.query_params["onboarded"]
        st.rerun()

selected_channel = st.pills(
    "Channels",
    options=list(CHANNELS.keys()),
    default=default_channel,
    selection_mode="single",
    label_visibility="collapsed",
)
if not selected_channel:
    selected_channel = "Featured"

if search_query != qp_query:
    if search_query.strip():
        st.query_params["q"] = search_query.strip()
    elif "q" in st.query_params:
        del st.query_params["q"]

desired_ch_key = CHANNEL_TO_QP_KEY.get(selected_channel, "Featured")
if desired_ch_key != qp_ch_key:
    if desired_ch_key == "Featured":
        if "ch" in st.query_params:
            del st.query_params["ch"]
    else:
        st.query_params["ch"] = desired_ch_key

filtered = df.copy()

if qp_mn_active:
    filtered = filtered[filtered["is_mongolian"]]

if selected_channel != "Featured":
    keywords = CHANNELS[selected_channel]
    pattern = "|".join(keywords)
    mask = (
        filtered["title"].str.contains(pattern, case=False, na=False) |
        filtered["tags"].str.contains(pattern, case=False, na=False) |
        filtered["pitch"].str.contains(pattern, case=False, na=False)
    )
    filtered = filtered[mask]

if duration_band == "Short Essay (5–20m)":
    filtered = filtered[(filtered["duration_min"] >= 5) & (filtered["duration_min"] < 20)]
elif duration_band == "Feature (20–60m)":
    filtered = filtered[(filtered["duration_min"] >= 20) & (filtered["duration_min"] <= 60)]
elif duration_band == "Deep Dive (60m+)":
    filtered = filtered[filtered["duration_min"] > 60]

if channel_size == "Micro (<50K subs)":
    filtered = filtered[filtered["channel_subs"] < 50_000]
elif channel_size == "Mid-Size (50K–500K)":
    filtered = filtered[(filtered["channel_subs"] >= 50_000) & (filtered["channel_subs"] <= 500_000)]

if outlier_only:
    filtered = filtered[filtered["outlier_ratio"] >= 2.5]

if search_query.strip() and vectorizer is not None:
    q_vec = vectorizer.transform([search_query.strip()])
    sim_scores = linear_kernel(q_vec, tfidf_matrix).flatten()
    filtered = filtered.assign(_sim=sim_scores[filtered.index])
    filtered = filtered[filtered["_sim"] > 0.04].copy()
    filtered["_rank"] = (filtered["_sim"] * 100) + np.log1p(filtered["gem_score"]) * 4
    filtered = filtered.sort_values("_rank", ascending=False)
else:
    if sort_by == "Gem Score":
        filtered = filtered.sort_values("gem_score", ascending=False)
    elif sort_by == "Breakout Multiplier":
        filtered = filtered.sort_values("outlier_ratio", ascending=False)
    elif sort_by == "Highest Approval":
        filtered = filtered.sort_values("like_ratio", ascending=False)
    elif sort_by == "Newest First":
        filtered = filtered.sort_values("published_at", ascending=False)
    elif sort_by == "Longest Runtime":
        filtered = filtered.sort_values("duration_min", ascending=False)

if st.session_state.show_analytics and not filtered.empty:
    render_analytics_drawer(filtered, df)

is_default_home = (
    not search_query.strip()
    and selected_channel == "Featured"
    and not qp_mn_active
    and duration_band == "All Lengths"
    and channel_size == "All Creators"
    and not outlier_only
    and sort_by == "Gem Score"
)

if is_default_home and len(filtered) >= 6:
    st.markdown(
        """
        <div class="section-header">
            <div class="section-title">Tonight's Broadcast · Breakout Essays</div>
            <div class="section-sub">High-approval videos outperforming channel baselines</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    breakout_pool = filtered[filtered["outlier_ratio"] >= 2.0].head(12)
    if len(breakout_pool) < 3:
        breakout_pool = filtered.head(6)
    picks = breakout_pool.head(3)
    b_cols = st.columns(3)
    for idx, (_, row) in enumerate(picks.iterrows()):
        with b_cols[idx]:
            avatar_url = row["channel_avatar"] or "https://www.gravatar.com/avatar/?d=mp"
            mn_badge = '<span class="ep-badge-mn">🇲🇳 MN</span>' if row.get("is_mongolian", False) else ""
            st.markdown(
                f"""
                <div class="ep-card">
                    <div class="ep-thumb-wrap">
                        <img src="{html.escape(str(row['thumbnail']))}" loading="lazy" />
                        <span class="ep-badge-outlier">{row['outlier_ratio']:.1f}x breakout</span>
                        {mn_badge}
                        <span class="ep-duration">{format_duration(row['duration_min'])}</span>
                    </div>
                    <div class="ep-body">
                        <div class="ep-channel-row">
                            <img class="ep-avatar" src="{html.escape(str(avatar_url))}" />
                            <span class="ep-channel-name">{html.escape(str(row['channel_title']))}</span>
                        </div>
                        <div class="ep-title">{html.escape(str(row['title']))}</div>
                        <div class="ep-pitch">{html.escape(str(row['pitch']))}</div>
                        <div class="ep-stats">
                            <span>{format_views(int(row['views']))} views</span>
                            <span class="stat-approval">{row['like_ratio']:.1f}% approval</span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            bc1, bc2 = st.columns([3, 1.3])
            with bc1:
                if st.button("Watch", key=f"hero_watch_{row['video_id']}", use_container_width=True):
                    open_screening_room(row["video_id"])
                    st.rerun()
            with bc2:
                in_q = row["video_id"] in st.session_state.watch_queue
                if st.button("✓ Saved" if in_q else "+ Save", key=f"hero_save_{row['video_id']}", use_container_width=True):
                    if in_q:
                        st.session_state.watch_queue.remove(row["video_id"])
                    else:
                        st.session_state.watch_queue.append(row["video_id"])
                    st.rerun()

if qp_mn_active:
    header_label = f"🇲🇳 Mongolia Broadcast ({len(filtered):,} episodes)"
elif search_query.strip():
    header_label = f"Results for “{html.escape(search_query.strip())}”"
elif selected_channel != "Featured":
    header_label = selected_channel
else:
    header_label = "The Archive"

st.markdown(
    f"""
    <div class="section-header">
        <div class="section-title">{header_label}</div>
        <div class="section-sub">{len(filtered):,} episodes matching</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if filtered.empty:
    st.info("No episodes matched those exact filters. Try broadening your runtime or clearing the search box.")
else:
    visible_df = filtered.head(st.session_state.page_limit)
    rows_list = list(visible_df.iterrows())

    for row_start in range(0, len(rows_list), 3):
        cols = st.columns(3)
        for col_idx in range(3):
            if row_start + col_idx >= len(rows_list):
                break
            _, row = rows_list[row_start + col_idx]
            with cols[col_idx]:
                avatar_url = row["channel_avatar"] or "https://www.gravatar.com/avatar/?d=mp"
                outlier_badge = (
                    f'<span class="ep-badge-outlier">{row["outlier_ratio"]:.1f}x breakout</span>'
                    if row["outlier_ratio"] >= 2.0
                    else ""
                )
                mn_badge = '<span class="ep-badge-mn">🇲🇳 MN</span>' if row.get("is_mongolian", False) else ""
                st.markdown(
                    f"""
                    <div class="ep-card">
                        <div class="ep-thumb-wrap">
                            <img src="{html.escape(str(row['thumbnail']))}" loading="lazy" />
                            {outlier_badge}
                            {mn_badge}
                            <span class="ep-duration">{format_duration(row['duration_min'])}</span>
                        </div>
                        <div class="ep-body">
                            <div class="ep-channel-row">
                                <img class="ep-avatar" src="{html.escape(str(avatar_url))}" />
                                <span class="ep-channel-name">{html.escape(str(row['channel_title']))}</span>
                            </div>
                            <div class="ep-title">{html.escape(str(row['title']))}</div>
                            <div class="ep-pitch">{html.escape(str(row['pitch']))}</div>
                            <div class="ep-stats">
                                <span>{format_views(int(row['views']))} views · {int(row['release_year'])}</span>
                                <span class="stat-approval">{row['like_ratio']:.1f}% approval</span>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                c1, c2 = st.columns([3, 1.3])
                with c1:
                    if st.button("Watch", key=f"grid_watch_{row['video_id']}", use_container_width=True):
                        open_screening_room(row["video_id"])
                        st.rerun()
                with c2:
                    in_q = row["video_id"] in st.session_state.watch_queue
                    if st.button("✓ Saved" if in_q else "+ Save", key=f"grid_save_{row['video_id']}", use_container_width=True):
                        if in_q:
                            st.session_state.watch_queue.remove(row["video_id"])
                        else:
                            st.session_state.watch_queue.append(row["video_id"])
                        st.rerun()

    if len(filtered) > st.session_state.page_limit:
        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        _, mid_col, _ = st.columns([1.5, 1, 1.5])
        with mid_col:
            remaining = len(filtered) - st.session_state.page_limit
            if st.button(f"Load More ({min(18, remaining)} of {remaining:,} remaining)", use_container_width=True):
                st.session_state.page_limit += 18
                st.rerun()

if st.session_state.active_video_id:
    render_screening_room(st.session_state.active_video_id, df, tfidf_matrix)
elif st.query_params.get("onboarded") != "1" and not st.session_state.welcome_dismissed:
    render_welcome_dialog(total_episodes, total_channels, mn_episodes)
