import os
import re
import html
import urllib.parse
import duckdb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="DEAD AIR — Late-Night Video Broadcast",
    page_icon="📻",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Editorial Magazine & Analog Broadcast Design System ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@500;600&display=swap');

    :root {
        --bg-canvas: #09090b;
        --bg-elevated: #121216;
        --bg-card: #16161b;
        --bg-card-hover: #1d1d24;
        --border-hairline: rgba(255, 255, 255, 0.09);
        --border-warm: rgba(255, 77, 45, 0.45);
        --accent-vermilion: #ff4d2d;
        --accent-gold: #eab308;
        --text-ink: #fafaf9;
        --text-secondary: #a1a1aa;
        --text-dim: #71717a;
    }

    header[data-testid="stHeader"],
    #MainMenu,
    footer,
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"],
    div[data-testid="stStatusWidget"] {
        display: none !important;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: var(--bg-canvas) !important;
        color: var(--text-ink);
    }

    .stApp {
        background:
            radial-gradient(ellipse 80% 45% at 50% -10%, rgba(255, 77, 45, 0.11), transparent),
            var(--bg-canvas) !important;
    }

    .block-container {
        max-width: 1340px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 4rem !important;
    }

    div[data-testid="stDialog"] div[role="dialog"] {
        background: #101014 !important;
        border: 1px solid rgba(255, 255, 255, 0.14) !important;
        border-radius: 20px !important;
        max-width: 920px !important;
        width: 92vw !important;
    }

    /* Editorial Masthead */
    .nav-shell {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        padding-bottom: 1.1rem;
        border-bottom: 1px solid var(--border-hairline);
        margin-bottom: 1.2rem;
    }
    .wordmark {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: 2.35rem;
        line-height: 1;
        letter-spacing: -0.02em;
        color: var(--text-ink);
        text-decoration: none !important;
    }
    .wordmark span {
        color: var(--accent-vermilion);
        font-style: italic;
    }
    .broadcast-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.74rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--text-secondary);
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .on-air-pill {
        background: rgba(255, 77, 45, 0.14);
        color: #ff785e;
        border: 1px solid rgba(255, 77, 45, 0.35);
        padding: 3px 9px;
        border-radius: 999px;
        font-weight: 600;
    }
    .mn-active-pill {
        background: linear-gradient(90deg, rgba(218, 32, 50, 0.22), rgba(0, 102, 179, 0.22));
        color: #fde047;
        border: 1px solid rgba(250, 204, 21, 0.45);
        padding: 3px 10px;
        border-radius: 999px;
        font-weight: 600;
    }

    /* Guide Cards */
    .guide-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 12px;
        margin: 14px 0 18px 0;
    }
    .guide-box {
        background: #16161c;
        border: 1px solid rgba(255, 255, 255, 0.09);
        border-radius: 14px;
        padding: 14px 15px;
    }
    .guide-tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #ff785e;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 6px;
    }
    .guide-heading {
        font-weight: 700;
        font-size: 0.96rem;
        color: #fafaf9;
        margin-bottom: 6px;
    }
    .guide-text {
        font-size: 0.81rem;
        line-height: 1.48;
        color: #a1a1aa;
    }

    /* Search Input */
    div[data-testid="stTextInput"] input {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border-hairline) !important;
        border-radius: 999px !important;
        color: var(--text-ink) !important;
        padding: 0.72rem 1.25rem !important;
        font-size: 0.94rem !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: var(--accent-vermilion) !important;
        box-shadow: 0 0 0 3px rgba(255, 77, 45, 0.16) !important;
    }

    /* Vibe Pills */
    div[data-testid="stPills"] button {
        background: transparent !important;
        border: 1px solid var(--border-hairline) !important;
        color: var(--text-secondary) !important;
        border-radius: 999px !important;
        font-size: 0.82rem !important;
        font-weight: 500 !important;
        padding: 0.38rem 0.95rem !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stPills"] button:hover {
        border-color: rgba(255,255,255,0.28) !important;
        color: var(--text-ink) !important;
    }
    div[data-testid="stPills"] button[aria-checked="true"],
    div[data-testid="stPills"] button[kind="pillsActive"] {
        background: var(--text-ink) !important;
        border-color: var(--text-ink) !important;
        color: #09090b !important;
        font-weight: 600 !important;
    }

    /* Hero Spotlight Card */
    .hero-link {
        text-decoration: none !important;
        color: inherit !important;
        display: block;
        margin: 1.1rem 0 2rem 0;
    }
    .hero-stage {
        display: grid;
        grid-template-columns: 1.25fr 1fr;
        background: linear-gradient(135deg, #16161c 0%, #101014 100%);
        border: 1px solid var(--border-hairline);
        border-radius: 22px;
        overflow: hidden;
        transition: border-color 0.25s ease, transform 0.25s ease;
    }
    .hero-link:hover .hero-stage {
        border-color: var(--border-warm);
        transform: translateY(-2px);
    }
    .hero-media {
        position: relative;
        aspect-ratio: 16 / 9;
        background: #000;
        overflow: hidden;
    }
    .hero-media img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.45s ease;
    }
    .hero-link:hover .hero-media img {
        transform: scale(1.03);
    }
    .hero-copy {
        padding: 1.8rem 2rem;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    .kicker {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.09em;
        color: var(--accent-vermilion);
        margin-bottom: 0.65rem;
    }
    .hero-headline {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: 2.05rem;
        line-height: 1.14;
        color: var(--text-ink);
        margin-bottom: 0.85rem;
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }
    .hero-deck {
        font-size: 0.9rem;
        line-height: 1.55;
        color: var(--text-secondary);
        display: -webkit-box;
        -webkit-line-clamp: 3;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 1.25rem;
    }
    .hero-cta-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding-top: 1rem;
        border-top: 1px solid var(--border-hairline);
    }
    .watch-pill {
        background: var(--accent-vermilion);
        color: #fff;
        font-weight: 600;
        font-size: 0.84rem;
        padding: 0.52rem 1.15rem;
        border-radius: 999px;
        display: inline-flex;
        align-items: center;
        gap: 7px;
    }

    .section-label {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.75rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--text-dim);
        margin: 0.4rem 0 0.9rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Magazine 2-Column Horizontal Card */
    .ed-link {
        text-decoration: none !important;
        color: inherit !important;
        display: block;
    }
    .ed-card {
        display: grid;
        grid-template-columns: 235px 1fr;
        gap: 16px;
        background: var(--bg-card);
        border: 1px solid var(--border-hairline);
        border-radius: 16px;
        padding: 12px;
        margin-bottom: 10px;
        transition: background 0.2s ease, border-color 0.2s ease, transform 0.2s ease;
    }
    .ed-link:hover .ed-card {
        background: var(--bg-card-hover);
        border-color: rgba(255, 255, 255, 0.22);
        transform: translateY(-2px);
    }
    .ed-thumb {
        position: relative;
        width: 100%;
        aspect-ratio: 16 / 9;
        border-radius: 10px;
        overflow: hidden;
        background: #000;
    }
    .ed-thumb img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.35s ease;
    }
    .ed-link:hover .ed-thumb img {
        transform: scale(1.05);
    }
    .runtime-chip {
        position: absolute;
        bottom: 6px;
        right: 6px;
        background: rgba(9, 9, 11, 0.86);
        color: #fafaf9;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        padding: 2px 6px;
        border-radius: 5px;
    }
    .ed-body {
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-width: 0;
    }
    .ed-title {
        font-size: 1.02rem;
        font-weight: 700;
        line-height: 1.32;
        color: var(--text-ink);
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 5px;
    }
    .ed-link:hover .ed-title {
        color: #ff785e;
    }
    .ed-excerpt {
        font-size: 0.8rem;
        color: var(--text-secondary);
        line-height: 1.4;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        margin-bottom: 8px;
    }
    .ed-footer {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 8px;
        font-size: 0.75rem;
        color: var(--text-dim);
    }
    .creator-pill {
        display: flex;
        align-items: center;
        gap: 7px;
        color: var(--text-secondary);
        font-weight: 500;
        overflow: hidden;
        white-space: nowrap;
        text-overflow: ellipsis;
    }
    .creator-pill img {
        width: 20px;
        height: 20px;
        border-radius: 50%;
        object-fit: cover;
    }
    .signal-tag {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.7rem;
        color: #fbbf24;
        white-space: nowrap;
    }

    div[data-testid="stButton"] button,
    div[data-testid="stLinkButton"] a,
    div[data-testid="stPopover"] button {
        background: var(--bg-elevated) !important;
        border: 1px solid var(--border-hairline) !important;
        color: var(--text-secondary) !important;
        border-radius: 999px !important;
        font-size: 0.8rem !important;
        font-weight: 500 !important;
        padding: 0.42rem 0.9rem !important;
        transition: all 0.16s ease !important;
    }
    div[data-testid="stButton"] button:hover,
    div[data-testid="stLinkButton"] a:hover,
    div[data-testid="stPopover"] button:hover {
        border-color: rgba(255, 255, 255, 0.28) !important;
        color: var(--text-ink) !important;
    }

    /* Highlighted Distinct Mongolia Button */
    div[data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(90deg, #b91c1c 0%, #1d4ed8 100%) !important;
        border: 1px solid rgba(250, 204, 21, 0.75) !important;
        color: #fef08a !important;
        font-weight: 700 !important;
        box-shadow: 0 0 18px rgba(220, 38, 38, 0.35) !important;
    }

    @media (max-width: 860px) {
        .hero-stage { grid-template-columns: 1fr; }
        .ed-card { grid-template-columns: 1fr; }
        .guide-grid { grid-template-columns: 1fr; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PARQUET_PATH = "episodes.parquet"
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

    mn_score += len(MN_EXCLUSIVE_CHARS.findall(t)) * 5
    foreign_score += len(KAZAKH_EXCLUSIVE_CHARS.findall(t)) * 12
    foreign_score += len(RUSSIAN_HEAVY_CHARS.findall(t)) * 6

    mn_score += len(MN_CORE_WORDS.findall(t)) * 4
    foreign_score += len(RU_STOPWORDS.findall(t)) * 4

    mn_score += len(MN_SUFFIXES.findall(t)) * 3
    mn_score += len(MN_DIPHTHONGS_LONG.findall(t)) * 1
    foreign_score += len(RU_SUFFIXES.findall(t)) * 3

    mn_score += len(MN_ROMANIZED.findall(t)) * 5
    mn_score += len(MN_META_ANCHORS.findall(t)) * 6

    return mn_score, foreign_score


def format_views(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.0f}K"
    return str(n)


def format_duration(mins: float) -> str:
    total_sec = int(mins * 60)
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m}:{s:02d}"


@st.cache_resource
def load_search_engine():
    if not os.path.exists(PARQUET_PATH):
        st.error("`episodes.parquet` not found. Run the GitHub Action harvester first.")
        st.stop()

    df = duckdb.sql(f"SELECT * FROM '{PARQUET_PATH}'").df()

    country_col = df["channel_country"].fillna("") if "channel_country" in df.columns else pd.Series("", index=df.index)
    full_text = (
        df["title"].fillna("")
        + " "
        + df["channel_title"].fillna("")
        + " "
        + df["tags"].fillna("")
        + " "
        + df["pitch"].fillna("")
    )

    scores = [score_language(t, c) for t, c in zip(full_text, country_col)]
    df["_mn_s"] = [s[0] for s in scores]
    df["_for_s"] = [s[1] for s in scores]

    allowed_country = ~country_col.isin(BLOCKED_COUNTRIES)
    video_is_mn = allowed_country & (
        ((country_col == "MN") & (df["_for_s"] <= df["_mn_s"]))
        | ((df["_mn_s"] >= 4) & (df["_mn_s"] > df["_for_s"] * 2))
    )

    # Channel-level consensus voting
    ch_agg = df.groupby("channel_id").agg(
        total_vids=("video_id", "count"),
        mn_vids=("_mn_s", lambda s: 0),  # placeholder overwritten below
        sum_mn=("_mn_s", "sum"),
        sum_for=("_for_s", "sum"),
    )
    ch_agg["mn_vids"] = video_is_mn.groupby(df["channel_id"]).sum()
    ch_agg["mn_ratio"] = ch_agg["mn_vids"] / ch_agg["total_vids"]

    verified_mn_channels = set(
        ch_agg[
            ((ch_agg["mn_vids"] >= 2) & (ch_agg["mn_ratio"] >= 0.35) & (ch_agg["sum_mn"] > ch_agg["sum_for"] * 2.5))
            | ((ch_agg["total_vids"] == 1) & (ch_agg["mn_vids"] == 1) & (ch_agg["sum_mn"] >= 6))
        ].index
    )

    df["is_mongolian"] = allowed_country & (
        ((country_col == "MN") & (df["_for_s"] <= df["_mn_s"]))
        | df["channel_id"].isin(verified_mn_channels)
    )
    df.drop(columns=["_mn_s", "_for_s"], inplace=True)

    corpus = (
        (df["title"].fillna("") + " ") * 3
        + (df["tags"].fillna("") + " ") * 2
        + df["pitch"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(
        max_features=30_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return df, vectorizer, tfidf_matrix


df, vectorizer, tfidf_matrix = load_search_engine()

# --- Session State & Query Params ---
if "page" not in st.session_state:
    st.session_state.page = int(st.query_params.get("p", 1))
if "seed_video_id" not in st.session_state:
    st.session_state.seed_video_id = st.query_params.get("seed", None)
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "seen_welcome" not in st.session_state:
    st.session_state.seen_welcome = False
if "mongolia_only" not in st.session_state:
    st.session_state.mongolia_only = st.query_params.get("mn", "0") == "1"

url_watch_id = st.query_params.get("watch", None)


def clear_watch_param():
    if "watch" in st.query_params:
        del st.query_params["watch"]


def mark_welcome_seen():
    st.session_state.seen_welcome = True


# --- First-Time Visitor Guide & Manual Help Modal ---
@st.dialog("WELCOME TO DEAD AIR // HOW IT WORKS", width="large", on_dismiss=mark_welcome_seen)
def open_guide_modal():
    st.markdown(
        """
        <div style="font-family:'Instrument Serif',serif; font-size:1.95rem; line-height:1.15; color:#fafaf9; margin-bottom:6px;">
            Algorithm-free discovery for underrated long-form YouTube.
        </div>
        <div style="font-size:0.88rem; color:#a1a1aa; margin-bottom:10px;">
            Dead Air scans thousands of independent video essays, documentaries, and deep-dive podcasts to surface breakout episodes that mainstream feeds bury.
        </div>
        <div class="guide-grid">
            <div class="guide-box">
                <div class="guide-tag">⚡ 1. Outlier Multiplier</div>
                <div class="guide-heading">43.9x Usual Views</div>
                <div class="guide-text">
                    Compares a video's views against that creator's typical video. If a small channel averages 5K views and one episode hits 220K, it scores <b>44x</b>—a massive signal of quality.
                </div>
            </div>
            <div class="guide-box">
                <div class="guide-tag">💎 2. Bayesian Approval</div>
                <div class="guide-heading">True Audience Love</div>
                <div class="guide-text">
                    Measures smoothed like-to-view ratio and comment depth, weighted toward independent creators under 350K views so genuine sleeper hits rise to the top.
                </div>
            </div>
            <div class="guide-box">
                <div class="guide-tag">🇲🇳 3. Regional & Vibe Filters</div>
                <div class="guide-heading">Mongolia Mode & Tuning</div>
                <div class="guide-text">
                    Toggle <b>🇲🇳 Mongolia</b> in the top bar for real Mongolian creators & podcasts, tap any card to screen it, or click <b>✦ Tune Feed Like This</b> inside the player.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Start Exploring the Vault →", use_container_width=True):
        st.session_state.seen_welcome = True
        st.rerun()


# --- Screening Room Modal ---
@st.dialog("DEAD AIR // SCREENING ROOM", width="large", on_dismiss=clear_watch_param)
def open_theater_modal(video_id: str):
    match = df[df["video_id"] == video_id]
    if match.empty:
        st.warning("Episode not found in vault index.")
        return

    prow = match.iloc[0]
    yt_url = f"https://www.youtube.com/watch?v={video_id}"

    st.markdown(
        f"""
        <div style="position:relative; width:100%; aspect-ratio:16/9; border-radius:14px; overflow:hidden; background:#000; margin-bottom:16px;">
            <iframe
                src="https://www.youtube.com/embed/{video_id}?autoplay=1&rel=0"
                style="position:absolute; inset:0; width:100%; height:100%; border:0;"
                allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
                allowfullscreen>
            </iframe>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"<div style='font-family:Instrument Serif,serif; font-size:1.85rem; line-height:1.18; margin-bottom:6px;'>{html.escape(prow['title'])}</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        f"**{prow['channel_title']}** • {format_views(prow['views'])} views "
        f"(channel usual: {format_views(prow['channel_median_views'])}) • "
        f"⚡ {prow['outlier_ratio']}x usual views • 💎 {prow['like_ratio']}% approval"
    )
    if prow.get("pitch"):
        st.write(prow["pitch"])

    m1, m2, m3 = st.columns([1.3, 1.3, 1.0], gap="small")
    with m1:
        st.link_button("↗ Watch on YouTube", yt_url, use_container_width=True)
    with m2:
        if st.button("✦ Tune Feed Like This", key=f"modal_sim_{video_id}", use_container_width=True):
            clear_watch_param()
            st.session_state.seed_video_id = video_id
            st.session_state.page = 1
            st.rerun()
    with m3:
        is_saved = video_id in st.session_state.watchlist
        if st.button("✓ In Queue" if is_saved else "+ Queue", key=f"modal_save_{video_id}", use_container_width=True):
            if is_saved:
                st.session_state.watchlist.remove(video_id)
            else:
                st.session_state.watchlist.append(video_id)
            st.rerun()


if url_watch_id:
    open_theater_modal(url_watch_id)
elif not st.session_state.seen_welcome:
    open_guide_modal()

mn_count = int(df["is_mongolian"].sum())
mode_badge = (
    f'<span class="mn-active-pill">🇲🇳 MONGOLIA VAULT ({mn_count:,})</span>'
    if st.session_state.mongolia_only
    else '<span class="on-air-pill">● ON AIR</span>'
)

# --- Editorial Masthead ---
st.markdown(
    f"""
    <div class="nav-shell">
        <a class="wordmark" href="?" target="_self">Dead <span>Air.</span></a>
        <div class="broadcast-meta">
            {mode_badge}
            <span>{len(df):,} TAPES ARCHIVED</span>
            <span>•</span>
            <span>{df['channel_id'].nunique():,} INDEPENDENT CREATORS</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Search, Distinct Mongolia Toggle, Filters, Random, Queue & Guide Bar ---
c_search, c_mn, c_tune, c_rand, c_queue, c_help = st.columns([3.5, 1.15, 0.85, 0.95, 0.85, 0.95], gap="small")
with c_search:
    search_query = st.text_input(
        "Search",
        value=st.query_params.get("q", ""),
        placeholder="Search essays, forgotten history, architecture, cinema, монгол подкаст...",
        label_visibility="collapsed",
        key="editorial_search",
    )
with c_mn:
    mn_label = f"🇲🇳 Mongolia ({mn_count})" if not st.session_state.mongolia_only else "🇲🇳 Mongolia ✓"
    if st.button(
        mn_label,
        type="primary" if st.session_state.mongolia_only else "secondary",
        use_container_width=True,
        help="Toggle genuine Mongolian creators & podcasts",
    ):
        clear_watch_param()
        st.session_state.mongolia_only = not st.session_state.mongolia_only
        st.session_state.page = 1
        if st.session_state.mongolia_only:
            st.query_params["mn"] = "1"
        elif "mn" in st.query_params:
            del st.query_params["mn"]
        st.rerun()
with c_tune:
    with st.popover("Filters", use_container_width=True):
        visibility_mode = st.radio(
            "Audience Scale",
            ["All Underrated", "Underground (< 50K views)", "Sleepers (< 250K views)"],
        )
        min_duration = st.slider("Minimum Runtime (min)", 5, 90, 10)
        topic_weight = st.slider("Topic Precision", 0.2, 1.0, 0.72)
with c_rand:
    if st.button("Random Tape", use_container_width=True):
        pool = df[df["is_mongolian"]] if st.session_state.mongolia_only and mn_count > 0 else df
        pick = pool.head(min(300, len(pool))).sample(1).iloc[0]
        st.query_params["watch"] = pick["video_id"]
        st.rerun()
with c_queue:
    with st.popover(f"Queue ({len(st.session_state.watchlist)})", use_container_width=True):
        if not st.session_state.watchlist:
            st.caption("Save episodes from any screening modal to build your late-night queue.")
        else:
            saved_df = df[df["video_id"].isin(st.session_state.watchlist)]
            for _, srow in saved_df.iterrows():
                st.markdown(f"**[{srow['title'][:46]}...](?watch={srow['video_id']})**")
                st.caption(f"{srow['channel_title']} • {format_duration(srow['duration_min'])}")
            if st.button("Clear Queue", use_container_width=True):
                st.session_state.watchlist = []
                st.rerun()
with c_help:
    if st.button("? Guide", use_container_width=True):
        open_guide_modal()

# --- Context-Aware Category Pills ---
if st.session_state.mongolia_only:
    VIBES = {
        "🇲🇳 All Mongolia": "",
        "🎙️ Podcasts & Talks": "подкаст ярилцлага дугаар",
        "😂 Comedy & Culture": "комеди хошин залуус энтертайнмент",
        "💼 Business & Tech": "бизнес стартап технологи санхүү хөрөнгө",
        "🎵 Music & Cinema": "хөгжим реп кино уран бүтээлч дуу",
        "🕵️ Crime & Psychology": "гэмт хэрэг нууц сэтгэл зүй",
        "🥊 Sports & Esports": "бөх спорт тулаан esports",
        "🏛️ History & Society": "түүх нийгэм улс төр соёл",
        "🪦 Silent Channels (1y+)": "__DORMANT__",
    }
    default_vibe = "🇲🇳 All Mongolia"
else:
    VIBES = {
        "Featured": "",
        "Science & Math": "science math physics quantum",
        "Forgotten History": "history war ancient empire forgotten",
        "Systems & Code": "programming software engineering computer systems",
        "Cinema & Media": "cinema film movie analysis director",
        "Game Design": "game design retrospective mechanics",
        "Space & Cosmos": "space nasa rocket astronomy",
        "Long Podcasts": "podcast interview conversation episode",
        "Silent Channels (1y+)": "__DORMANT__",
    }
    default_vibe = "Featured"

selected_vibe = st.pills(
    "Channel",
    options=list(VIBES.keys()),
    default=default_vibe,
    label_visibility="collapsed",
)
vibe_query = VIBES.get(selected_vibe, "") if selected_vibe else ""

# --- Ranking Logic ---
ranked = df[df["duration_min"] >= min_duration].copy()

if st.session_state.mongolia_only:
    ranked = ranked[ranked["is_mongolian"]]

if visibility_mode == "Underground (< 50K views)":
    ranked = ranked[ranked["views"] < 50_000]
elif visibility_mode == "Sleepers (< 250K views)":
    ranked = ranked[ranked["views"] < 250_000]

active_query = search_query.strip() or vibe_query

if active_query == "__DORMANT__":
    ranked = ranked[ranked["days_channel_silent"] >= 365].sort_values("gem_score", ascending=False)
elif st.session_state.seed_video_id and not search_query.strip():
    seed_matches = df.index[df["video_id"] == st.session_state.seed_video_id].tolist()
    if seed_matches:
        seed_idx = seed_matches[0]
        seed_row = df.loc[seed_idx]
        sims = cosine_similarity(tfidf_matrix[seed_idx], tfidf_matrix).flatten()
        ranked["relevance"] = sims[ranked.index]
        ranked = ranked[ranked["channel_id"] != seed_row["channel_id"]]
        norm_gem = ranked["gem_score"] / (ranked["gem_score"].max() or 1.0)
        ranked["feed_score"] = (ranked["relevance"] ** topic_weight) * (0.35 + 0.65 * norm_gem)
        ranked = ranked.sort_values("feed_score", ascending=False)

        b1, b2 = st.columns([5, 1])
        with b1:
            st.info(f"Tuned to episodes resonant with **{seed_row['title']}** ({seed_row['channel_title']})")
        with b2:
            if st.button("Reset", use_container_width=True):
                st.session_state.seed_video_id = None
                if "seed" in st.query_params:
                    del st.query_params["seed"]
                st.rerun()
elif active_query:
    q_vec = vectorizer.transform([active_query])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked["relevance"] = sims[ranked.index]
    matched = ranked[ranked["relevance"] > 0.03].copy()
    if matched.empty:
        q_low = active_query.lower()
        matched = ranked[
            ranked["title"].str.lower().str.contains(q_low, na=False)
            | ranked["pitch"].str.lower().str.contains(q_low, na=False)
        ].copy()
        matched["relevance"] = 0.5
    if not matched.empty:
        norm_gem = matched["gem_score"] / (matched["gem_score"].max() or 1.0)
        matched["feed_score"] = (matched["relevance"] ** topic_weight) * (0.3 + 0.7 * norm_gem)
        ranked = matched.sort_values("feed_score", ascending=False)
    else:
        ranked = ranked.sort_values("gem_score", ascending=False)
else:
    ranked = ranked.sort_values("gem_score", ascending=False)


def make_watch_href(video_id: str) -> str:
    params = {"watch": video_id, "p": str(st.session_state.page)}
    if st.session_state.mongolia_only:
        params["mn"] = "1"
    if search_query.strip():
        params["q"] = search_query.strip()
    if st.session_state.seed_video_id:
        params["seed"] = st.session_state.seed_video_id
    return "?" + urllib.parse.urlencode(params)


if ranked.empty:
    st.info(
        "No Mongolian creator videos matched this filter yet. "
        "Run **Actions → Populate Video Vault → Run workflow** on GitHub to harvest more Mongolian channels!"
    )
    st.stop()

# --- Hero Broadcast Feature (Page 1) ---
PAGE_SIZE = 16
if st.session_state.page == 1 and len(ranked) > 0:
    hero = ranked.iloc[0]
    hero_href = make_watch_href(hero["video_id"])
    hero_avatar = hero.get("channel_avatar") or "https://www.gstatic.com/youtube/img/creator/no_profile_image.png"
    hero_prefix = "🇲🇳 MONGOLIA FEATURED" if st.session_state.mongolia_only else "FEATURED BROADCAST"
    st.markdown(
        f"""
        <a class="hero-link" href="{hero_href}" target="_self">
            <div class="hero-stage">
                <div class="hero-media">
                    <img src="{hero['thumbnail']}" />
                </div>
                <div class="hero-copy">
                    <div>
                        <div class="kicker">{hero_prefix} • {hero['outlier_ratio']}X USUAL CHANNEL VIEWS • {format_duration(hero['duration_min'])}</div>
                        <div class="hero-headline">{html.escape(str(hero['title']))}</div>
                        <div class="hero-deck">{html.escape(str(hero['pitch'] or 'An exceptional deep-dive episode selected by Bayesian audience reception.'))}</div>
                    </div>
                    <div class="hero-cta-row">
                        <div class="creator-pill">
                            <img src="{hero_avatar}" />
                            <span>{html.escape(str(hero['channel_title']))} • {format_views(hero['views'])} views (avg {format_views(hero['channel_median_views'])})</span>
                        </div>
                        <span class="watch-pill">▶ Screen Now</span>
                    </div>
                </div>
            </div>
        </a>
        """,
        unsafe_allow_html=True,
    )
    grid_source = ranked.iloc[1:]
else:
    grid_source = ranked

# --- 2-Column Magazine Feed ---
total_pages = max(1, (len(grid_source) + PAGE_SIZE - 1) // PAGE_SIZE)
st.session_state.page = min(st.session_state.page, total_pages)
start_idx = (st.session_state.page - 1) * PAGE_SIZE
page_df = grid_source.iloc[start_idx : start_idx + PAGE_SIZE]

scope_label = "🇲🇳 MONGOLIAN PROGRAMMING" if st.session_state.mongolia_only else "CURATED PROGRAMMING"
st.markdown(
    f"""
    <div class="section-label">
        <span>{scope_label}</span>
        <span>SHOWING {len(page_df)} OF {len(ranked):,} EPISODES</span>
    </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns(2, gap="medium")

for idx, (_, row) in enumerate(page_df.iterrows()):
    vid = row["video_id"]
    href = make_watch_href(vid)
    avatar = row.get("channel_avatar") or "https://www.gstatic.com/youtube/img/creator/no_profile_image.png"
    silent_note = f" • {round(row['days_channel_silent'] / 365, 1)}y silent" if row["days_channel_silent"] >= 365 else ""

    target_col = left_col if idx % 2 == 0 else right_col
    with target_col:
        st.markdown(
            f"""
            <a class="ed-link" href="{href}" target="_self">
                <div class="ed-card">
                    <div class="ed-thumb">
                        <img src="{row['thumbnail']}" loading="lazy" />
                        <span class="runtime-chip">{format_duration(row['duration_min'])}</span>
                    </div>
                    <div class="ed-body">
                        <div>
                            <div class="ed-title">{html.escape(str(row['title']))}</div>
                            <div class="ed-excerpt">{html.escape(str(row['pitch'] or 'Long-form independent broadcast.'))}</div>
                        </div>
                        <div class="ed-footer">
                            <div class="creator-pill">
                                <img src="{avatar}" loading="lazy" />
                                <span>{html.escape(str(row['channel_title']))} • {format_views(row['views'])}</span>
                            </div>
                            <span class="signal-tag">{row['outlier_ratio']}x usual • {row['like_ratio']}% approval{silent_note}</span>
                        </div>
                    </div>
                </div>
            </a>
            """,
            unsafe_allow_html=True,
        )

# --- Minimalist Pagination ---
st.markdown("<br/>", unsafe_allow_html=True)
p1, p2, p3 = st.columns([1, 2, 1])
with p1:
    if st.button("← Earlier", disabled=(st.session_state.page <= 1), use_container_width=True):
        clear_watch_param()
        st.session_state.page -= 1
        st.rerun()
with p2:
    st.markdown(
        f"<div style='text-align:center; padding-top:7px; font-family:IBM Plex Mono,monospace; font-size:0.76rem; color:#71717a;'>"
        f"REEL {st.session_state.page} OF {total_pages}</div>",
        unsafe_allow_html=True,
    )
with p3:
    if st.button("More Tapes →", disabled=(st.session_state.page >= total_pages), use_container_width=True):
        clear_watch_param()
        st.session_state.page += 1
        st.rerun()
