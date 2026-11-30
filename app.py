import os
import duckdb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Deep Cut — Underrated YouTube Vault",
    page_icon="▶️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- YouTube-Inspired Dark Grid Styling ---
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; max-width: 1440px; }
    .thumb-wrap {
        position: relative;
        width: 100%;
        border-radius: 12px;
        overflow: hidden;
        aspect-ratio: 16 / 9;
        background: #111;
        margin-bottom: 10px;
    }
    .thumb-wrap img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .dur-pill {
        position: absolute;
        bottom: 8px;
        right: 8px;
        background: rgba(0, 0, 0, 0.85);
        color: #fff;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 2px 6px;
        border-radius: 4px;
    }
    .gem-pill {
        position: absolute;
        top: 8px;
        left: 8px;
        background: rgba(16, 185, 129, 0.92);
        color: #042f2e;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 2px 8px;
        border-radius: 6px;
    }
    .vid-title {
        font-size: 0.98rem;
        font-weight: 600;
        line-height: 1.35;
        margin-bottom: 4px;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.65rem;
    }
    .vid-meta {
        font-size: 0.82rem;
        color: #9ca3af;
        line-height: 1.4;
        margin-bottom: 8px;
    }
    .tag-chip {
        display: inline-block;
        background: #1f2937;
        color: #d1d5db;
        font-size: 0.72rem;
        padding: 2px 7px;
        border-radius: 6px;
        margin-right: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PARQUET_PATH = "episodes.parquet"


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
    """Loads Parquet via DuckDB and builds fast TF-IDF index once in memory."""
    if not os.path.exists(PARQUET_PATH):
        st.error("`episodes.parquet` not found. Run `python harvester.py` first to build your video database.")
        st.stop()

    df = duckdb.sql(f"SELECT * FROM '{PARQUET_PATH}'").df()

    # Weight title 3x and tags 2x so topic searches lock onto true subject matter
    corpus = (
        (df["title"].fillna("") + " ") * 3
        + (df["tags"].fillna("") + " ") * 2
        + df["pitch"].fillna("")
    ).tolist()

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=25_000,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    return df, vectorizer, tfidf_matrix


df, vectorizer, tfidf_matrix = load_search_engine()

# --- Session State ---
if "playing_id" not in st.session_state:
    st.session_state.playing_id = None
if "page" not in st.session_state:
    st.session_state.page = 1
if "topic_query" not in st.session_state:
    st.session_state.topic_query = ""
if "seed_video_id" not in st.session_state:
    st.session_state.seed_video_id = None

# --- Top YouTube-Style Search & Header Bar ---
top1, top2, top3 = st.columns([1.4, 3.6, 1.2])
with top1:
    st.markdown("### ▶️ Deep Cut")
with top2:
    query_input = st.text_input(
        "Search",
        value=st.session_state.topic_query,
        placeholder="Search any topic (e.g. cold war submarines, indie game dev, math paradox, architecture)...",
        label_visibility="collapsed",
    )
    if query_input != st.session_state.topic_query:
        st.session_state.topic_query = query_input
        st.session_state.seed_video_id = None
        st.session_state.page = 1
with top3:
    if st.button("🎲 Surprise Gem", use_container_width=True):
        top_gems = df.head(min(300, len(df)))
        pick = top_gems.sample(1).iloc[0]
        st.session_state.seed_video_id = pick["video_id"]
        st.session_state.playing_id = pick["video_id"]
        st.session_state.page = 1

# --- Quick Topic / Vibe Chips ---
chip_cols = st.columns(8)
quick_chips = [
    ("🔥 All Gems", ""),
    ("🧠 Science & Math", "science math physics"),
    ("🏛️ History", "history war ancient empire"),
    ("💻 Tech & Code", "programming software engineering computer"),
    ("🎬 Film & Media", "cinema film movie analysis"),
    ("🎮 Game Design", "game design retrospective mechanics"),
    ("🚀 Space", "space nasa rocket astronomy"),
    ("🪦 Dormant Vault", "__DORMANT__"),
]

for idx, (label, val) in enumerate(quick_chips):
    with chip_cols[idx]:
        if st.button(label, use_container_width=True, key=f"chip_{idx}"):
            st.session_state.topic_query = val
            st.session_state.seed_video_id = None
            st.session_state.page = 1
            st.rerun()

# --- Optional Fine-Tuning Sidebar ---
with st.sidebar:
    st.header("🎛️ Feed Tuning")
    st.caption(f"Database: **{len(df):,}** videos • **{df['channel_id'].nunique():,}** channels")
    visibility_mode = st.radio(
        "Visibility Tier",
        ["All Underrated Gems", "True Underground (< 50K views)", "Mid-Size Sleepers (< 250K views)"],
    )
    min_duration = st.slider("Min Length (minutes)", 5, 60, 8)
    topic_weight = st.slider(
        "Topic Strictness vs. Gem Quality",
        min_value=0.2,
        max_value=1.0,
        value=0.7,
        help="Higher = sticks tightly to your searched topic; Lower = blends in broader top-rated hidden gems.",
    )

# --- Ranking & Topic-Leaning Recommendation Engine ---
ranked = df[df["duration_min"] >= min_duration].copy()

if visibility_mode == "True Underground (< 50K views)":
    ranked = ranked[ranked["views"] < 50_000]
elif visibility_mode == "Mid-Size Sleepers (< 250K views)":
    ranked = ranked[ranked["views"] < 250_000]

active_query = st.session_state.topic_query.strip()

if active_query == "__DORMANT__":
    ranked = ranked[ranked["days_channel_silent"] >= 365].sort_values("gem_score", ascending=False)
    st.caption("Showing highest-rated episodes from channels silent for 1+ year.")

elif st.session_state.seed_video_id:
    seed_matches = df.index[df["video_id"] == st.session_state.seed_video_id].tolist()
    if seed_matches:
        seed_idx = seed_matches[0]
        seed_row = df.loc[seed_idx]
        sims = cosine_similarity(tfidf_matrix[seed_idx], tfidf_matrix).flatten()
        ranked["relevance"] = sims[ranked.index]
        # Exclude same channel so it recommends fresh creators in the same vibe
        ranked = ranked[ranked["channel_id"] != seed_row["channel_id"]]
        norm_gem = ranked["gem_score"] / (ranked["gem_score"].max() or 1.0)
        ranked["feed_score"] = (ranked["relevance"] ** topic_weight) * (0.35 + 0.65 * norm_gem)
        ranked = ranked.sort_values("feed_score", ascending=False)
        st.info(
            f"Leaning feed toward videos like **{seed_row['title']}** ({seed_row['channel_title']})",
            icon="✨",
        )

elif active_query:
    q_vec = vectorizer.transform([active_query])
    sims = cosine_similarity(q_vec, tfidf_matrix).flatten()
    ranked["relevance"] = sims[ranked.index]

    # Keep strong matches, plus semantically adjacent videos, ranked by Relevance * Gem Quality
    matched = ranked[ranked["relevance"] > 0.03].copy()
    if matched.empty:
        # Fallback substring search if query uses rare words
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
        st.caption(f"Found **{len(ranked):,}** underrated episodes leaning toward **“{active_query}”**")
    else:
        st.warning(f"No close matches for '{active_query}'. Showing top overall hidden gems:")
        ranked = ranked.sort_values("gem_score", ascending=False)
else:
    ranked = ranked.sort_values("gem_score", ascending=False)

# --- 3-Column YouTube Video Grid ---
PAGE_SIZE = 18
total_pages = max(1, (len(ranked) + PAGE_SIZE - 1) // PAGE_SIZE)
st.session_state.page = min(st.session_state.page, total_pages)
start_idx = (st.session_state.page - 1) * PAGE_SIZE
page_df = ranked.iloc[start_idx : start_idx + PAGE_SIZE]

cols = st.columns(3, gap="medium")

for i, (_, row) in enumerate(page_df.iterrows()):
    vid = row["video_id"]
    yt_url = f"https://www.youtube.com/watch?v={vid}"
    with cols[i % 3]:
        with st.container(border=True):
            # Inline player ONLY for the currently clicked video (keeps page load instant)
            if st.session_state.playing_id == vid:
                st.video(yt_url)
            else:
                dur_str = format_duration(row["duration_min"])
                badge_txt = f"🔥 {row['outlier_ratio']}x Avg • 💎 {row['like_ratio']}%"
                st.markdown(
                    f"""
                    <div class="thumb-wrap">
                        <img src="{row['thumbnail']}" loading="lazy" />
                        <div class="gem-pill">{badge_txt}</div>
                        <div class="dur-pill">{dur_str}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown(f'<div class="vid-title" title="{row["title"]}">{row["title"]}</div>', unsafe_allow_html=True)

            silent_tag = (
                f" • 🪦 {round(row['days_channel_silent'] / 365, 1)}y silent"
                if row["days_channel_silent"] >= 365
                else ""
            )
            st.markdown(
                f'<div class="vid-meta"><b>{row["channel_title"]}</b><br/>'
                f'{format_views(row["views"])} views (avg {format_views(row["channel_median_views"])}) • '
                f'{row["release_year"]}{silent_tag}</div>',
                unsafe_allow_html=True,
            )

            b1, b2 = st.columns(2)
            with b1:
                if st.button("▶ Play Here", key=f"play_{vid}", use_container_width=True):
                    st.session_state.playing_id = vid
                    st.rerun()
            with b2:
                if st.button("✨ More Like This", key=f"lean_{vid}", use_container_width=True):
                    st.session_state.seed_video_id = vid
                    st.session_state.topic_query = ""
                    st.session_state.page = 1
                    st.rerun()

# --- Pagination Controls ---
st.divider()
p1, p2, p3 = st.columns([1, 2, 1])
with p1:
    if st.button("← Previous Page", disabled=(st.session_state.page <= 1), use_container_width=True):
        st.session_state.page -= 1
        st.rerun()
with p2:
    st.markdown(
        f"<div style='text-align:center; padding-top:6px; color:#9ca3af;'>Page <b>{st.session_state.page}</b> of <b>{total_pages}</b> ({len(ranked):,} videos)</div>",
        unsafe_allow_html=True,
    )
with p3:
    if st.button("Next Page →", disabled=(st.session_state.page >= total_pages), use_container_width=True):
        st.session_state.page += 1
        st.rerun()
