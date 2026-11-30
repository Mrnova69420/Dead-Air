import os
import html
import urllib.parse
import duckdb
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="DEAD AIR // Underground Video Vault",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# --- Aggressive Chrome Removal & Custom YouTube-Style Vault CSS ---
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    :root {
        --bg-void: #07080b;
        --bg-surface: #0e1016;
        --bg-card: #13161f;
        --bg-card-hover: #181c28;
        --border-subtle: rgba(255, 255, 255, 0.08);
        --border-glow: rgba(16, 185, 129, 0.55);
        --accent-emerald: #10b981;
        --accent-amber: #f59e0b;
        --text-primary: #f3f4f6;
        --text-muted: #9ca3af;
    }

    header[data-testid="stHeader"],
    #MainMenu,
    footer,
    div[data-testid="stToolbar"],
    div[data-testid="stDecoration"],
    div[data-testid="stStatusWidget"] {
        display: none !important;
        visibility: hidden !important;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        background-color: var(--bg-void) !important;
        color: var(--text-primary);
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(16, 185, 129, 0.09) 0%, transparent 38%),
            radial-gradient(circle at 85% 5%, rgba(245, 158, 11, 0.06) 0%, transparent 35%),
            var(--bg-void) !important;
    }

    .block-container {
        padding-top: 1.2rem !important;
        padding-bottom: 3rem !important;
        max-width: 1480px !important;
    }

    /* Make Theater Dialog Extra Wide & Sleek */
    div[data-testid="stDialog"] div[role="dialog"] {
        background: #0d1017 !important;
        border: 1px solid rgba(16, 185, 129, 0.35) !important;
        border-radius: 18px !important;
        max-width: 960px !important;
        width: 92vw !important;
    }

    /* Masthead */
    .masthead {
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.6rem 0 1.1rem 0;
        border-bottom: 1px solid var(--border-subtle);
        margin-bottom: 1.2rem;
    }
    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    .live-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: var(--accent-emerald);
        box-shadow: 0 0 12px var(--accent-emerald);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(0.88); }
    }
    .brand-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.45rem;
        font-weight: 800;
        letter-spacing: -0.04em;
        color: #fff;
        text-decoration: none;
    }
    .brand-sub {
        font-size: 0.8rem;
        color: var(--text-muted);
        background: rgba(255,255,255,0.04);
        border: 1px solid var(--border-subtle);
        padding: 3px 10px;
        border-radius: 999px;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Search Input */
    div[data-testid="stTextInput"] input {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        color: #fff !important;
        padding: 0.7rem 1rem !important;
        font-size: 0.95rem !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: var(--accent-emerald) !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.15) !important;
    }

    /* Vibe Pills */
    div[data-testid="stPills"] button {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        color: var(--text-muted) !important;
        border-radius: 999px !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.9rem !important;
    }
    div[data-testid="stPills"] button[aria-checked="true"],
    div[data-testid="stPills"] button[kind="pillsActive"] {
        background: rgba(16, 185, 129, 0.16) !important;
        border-color: var(--accent-emerald) !important;
        color: #6ee7b7 !important;
    }

    /* Clickable YouTube-Style Card */
    .card-link {
        text-decoration: none !important;
        color: inherit !important;
        display: block;
        cursor: pointer;
    }
    .vault-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
        transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
        margin-bottom: 0.55rem;
    }
    .card-link:hover .vault-card {
        transform: translateY(-4px);
        border-color: var(--border-glow);
        box-shadow: 0 14px 30px -10px rgba(0, 0, 0, 0.8);
        background: var(--bg-card-hover);
    }
    .thumb-stage {
        position: relative;
        width: 100%;
        aspect-ratio: 16 / 9;
        background: #050608;
        overflow: hidden;
    }
    .thumb-stage img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        transition: transform 0.35s ease;
    }
    .card-link:hover .thumb-stage img {
        transform: scale(1.05);
    }
    .play-overlay {
        position: absolute;
        inset: 0;
        display: flex;
        align-items: center;
        justify-content: center;
        background: rgba(0, 0, 0, 0.28);
        opacity: 0;
        transition: opacity 0.2s ease;
    }
    .card-link:hover .play-overlay {
        opacity: 1;
    }
    .play-circle {
        width: 52px;
        height: 52px;
        border-radius: 50%;
        background: rgba(16, 185, 129, 0.94);
        color: #022c22;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.25rem;
        font-weight: 800;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.6);
    }
    .badge-row {
        position: absolute;
        top: 10px;
        left: 10px;
        right: 10px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        z-index: 2;
    }
    .gem-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.92);
        color: #022c22;
    }
    .outlier-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.92);
        color: #271700;
    }
    .dur-tag {
        position: absolute;
        bottom: 9px;
        right: 10px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.73rem;
        font-weight: 700;
        background: rgba(0, 0, 0, 0.85);
        border: 1px solid rgba(255,255,255,0.14);
        color: #f9fafb;
        padding: 2px 7px;
        border-radius: 6px;
        z-index: 2;
    }
    .card-body {
        padding: 13px 14px 12px 14px;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        line-height: 1.35;
        color: #f9fafb;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.65rem;
        margin-bottom: 8px;
    }
    .card-link:hover .card-title {
        color: #6ee7b7;
    }
    .card-pitch {
        font-size: 0.79rem;
        color: #9ca3af;
        line-height: 1.42;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        min-height: 2.24rem;
        margin-bottom: 10px;
    }
    .channel-strip {
        display: flex;
        align-items: center;
        gap: 9px;
        padding-top: 9px;
        border-top: 1px solid rgba(255,255,255,0.06);
    }
    .channel-avatar {
        width: 26px;
        height: 26px;
        border-radius: 50%;
        object-fit: cover;
        border: 1px solid rgba(255,255,255,0.15);
        flex-shrink: 0;
    }
    .channel-info {
        font-size: 0.78rem;
        line-height: 1.3;
        color: #d1d5db;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    .channel-stats {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        color: #6b7280;
    }

    /* Action Buttons */
    div[data-testid="stButton"] button,
    div[data-testid="stLinkButton"] a {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        color: #e5e7eb !important;
        border-radius: 10px !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        padding: 0.4rem 0.6rem !important;
        transition: all 0.16s ease !important;
    }
    div[data-testid="stButton"] button:hover,
    div[data-testid="stLinkButton"] a:hover {
        border-color: var(--accent-emerald) !important;
        color: #6ee7b7 !important;
        background: rgba(16, 185, 129, 0.08) !important;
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
    if not os.path.exists(PARQUET_PATH):
        st.error("`episodes.parquet` not found. Run the GitHub Action harvester first.")
        st.stop()

    df = duckdb.sql(f"SELECT * FROM '{PARQUET_PATH}'").df()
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

# --- Session State & URL Query Params ---
if "page" not in st.session_state:
    st.session_state.page = int(st.query_params.get("p", 1))
if "seed_video_id" not in st.session_state:
    st.session_state.seed_video_id = st.query_params.get("seed", None)
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []

# Sync URL query param (?watch=VIDEO_ID) when user taps any card thumbnail/title
url_watch_id = st.query_params.get("watch", None)


def clear_watch_param():
    if "watch" in st.query_params:
        del st.query_params["watch"]


# --- Instant Cinema Theater Modal (Opens Right Over Current Scroll Position) ---
@st.dialog("DEAD AIR // SCREENING ROOM", width="large", on_dismiss=clear_watch_param)
def open_theater_modal(video_id: str):
    match = df[df["video_id"] == video_id]
    if match.empty:
        st.warning("Episode not found in current vault index.")
        return

    prow = match.iloc[0]
    yt_url = f"https://www.youtube.com/watch?v={video_id}"

    # Autoplay embedded YouTube iframe so tapping a card starts playback immediately
    st.markdown(
        f"""
        <div style="position:relative; width:100%; aspect-ratio:16/9; border-radius:12px; overflow:hidden; background:#000; margin-bottom:14px;">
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

    st.markdown(f"### {prow['title']}")
    st.caption(
        f"**{prow['channel_title']}** ({format_views(prow['channel_subs'])} subs) • "
        f"{format_views(prow['views'])} views (median {format_views(prow['channel_median_views'])}) • "
        f"⚡ {prow['outlier_ratio']}x breakout • 💎 {prow['like_ratio']}% like score"
    )
    if prow.get("pitch"):
        st.write(prow["pitch"])

    m1, m2, m3 = st.columns([1.4, 1.4, 1.0], gap="small")
    with m1:
        st.link_button("↗ Open on YouTube", yt_url, use_container_width=True)
    with m2:
        if st.button("✨ More Like This", key=f"modal_sim_{video_id}", use_container_width=True):
            clear_watch_param()
            st.session_state.seed_video_id = video_id
            st.session_state.page = 1
            st.rerun()
    with m3:
        is_saved = video_id in st.session_state.watchlist
        if st.button("✓ Saved" if is_saved else "+ Save", key=f"modal_save_{video_id}", use_container_width=True):
            if is_saved:
                st.session_state.watchlist.remove(video_id)
            else:
                st.session_state.watchlist.append(video_id)
            st.rerun()


if url_watch_id:
    open_theater_modal(url_watch_id)

# --- Masthead Bar ---
st.markdown(
    f"""
    <div class="masthead">
        <div class="brand-lockup">
            <div class="live-dot"></div>
            <a class="brand-title" href="?" target="_self">DEAD AIR // VAULT</a>
            <div class="brand-sub">{len(df):,} GEMS • {df['channel_id'].nunique():,} CREATORS</div>
        </div>
        <div class="brand-sub">TAP ANY THUMBNAIL TO SCREEN</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Search, Surprise & Filter Popover Bar ---
s1, s2, s3, s4 = st.columns([4.2, 1.1, 1.1, 1.0], gap="small")
with s1:
    search_query = st.text_input(
        "Search Vault",
        value=st.query_params.get("q", ""),
        placeholder="Search forgotten history, distributed systems, cold war, film essays, architecture...",
        label_visibility="collapsed",
        key="main_search_input",
    )
with s2:
    if st.button("🎲 Surprise", use_container_width=True):
        pick = df.head(min(350, len(df))).sample(1).iloc[0]
        st.query_params["watch"] = pick["video_id"]
        st.rerun()
with s3:
    with st.popover("🎛️ Tune Feed", use_container_width=True):
        visibility_mode = st.radio(
            "Visibility Tier",
            ["All Gems", "True Underground (< 50K)", "Mid-Size Sleepers (< 250K)"],
        )
        min_duration = st.slider("Min Length (mins)", 5, 90, 10)
        topic_weight = st.slider("Topic Strictness", 0.2, 1.0, 0.72)
with s4:
    with st.popover(f"🔖 Saved ({len(st.session_state.watchlist)})", use_container_width=True):
        if not st.session_state.watchlist:
            st.caption("Click **+ Save** on any video to queue it here.")
        else:
            saved_df = df[df["video_id"].isin(st.session_state.watchlist)]
            for _, srow in saved_df.iterrows():
                st.markdown(f"**[{srow['title'][:48]}...](?watch={srow['video_id']})**")
                st.caption(f"{srow['channel_title']} • {format_duration(srow['duration_min'])}")
            if st.button("Clear Saved", use_container_width=True):
                st.session_state.watchlist = []
                st.rerun()

# --- Category Pills ---
VIBES = {
    "🔥 Top Gems": "",
    "🧠 Science & Math": "science math physics quantum",
    "🏛️ Forgotten History": "history war ancient empire forgotten",
    "💻 Systems & Code": "programming software engineering computer systems",
    "🎬 Cinema & Media": "cinema film movie analysis director",
    "🎮 Game Design": "game design retrospective mechanics",
    "🚀 Space & Cosmos": "space nasa rocket astronomy",
    "🎙️ Deep Podcasts": "podcast interview conversation episode",
    "🪦 Dormant Vault (1y+)": "__DORMANT__",
}

selected_vibe = st.pills(
    "Vibe",
    options=list(VIBES.keys()),
    default="🔥 Top Gems",
    label_visibility="collapsed",
)
vibe_query = VIBES.get(selected_vibe, "") if selected_vibe else ""

# --- Ranking & Recommendation Engine ---
ranked = df[df["duration_min"] >= min_duration].copy()

if visibility_mode == "True Underground (< 50K)":
    ranked = ranked[ranked["views"] < 50_000]
elif visibility_mode == "Mid-Size Sleepers (< 250K)":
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

        banner_c1, banner_c2 = st.columns([5, 1])
        with banner_c1:
            st.info(f"Leaning feed toward episodes like **{seed_row['title']}** ({seed_row['channel_title']})", icon="✨")
        with banner_c2:
            if st.button("Reset Similarity", use_container_width=True):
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

# --- 3-Column Tappable YouTube Grid ---
PAGE_SIZE = 18
total_pages = max(1, (len(ranked) + PAGE_SIZE - 1) // PAGE_SIZE)
st.session_state.page = min(st.session_state.page, total_pages)
start_idx = (st.session_state.page - 1) * PAGE_SIZE
page_df = ranked.iloc[start_idx : start_idx + PAGE_SIZE]

cols = st.columns(3, gap="medium")

for i, (_, row) in enumerate(page_df.iterrows()):
    vid = row["video_id"]
    safe_title = html.escape(str(row["title"]))
    safe_channel = html.escape(str(row["channel_title"]))
    safe_pitch = html.escape(str(row["pitch"] or "Deep-dive long-form episode."))
    avatar = row.get("channel_avatar") or "https://www.gstatic.com/youtube/img/creator/no_profile_image.png"
    silent_str = f" • 🪦 {round(row['days_channel_silent'] / 365, 1)}y silent" if row["days_channel_silent"] >= 365 else ""

    # Preserve current page/query in link so opening & closing modal keeps your exact feed spot
    link_params = {"watch": vid, "p": str(st.session_state.page)}
    if search_query.strip():
        link_params["q"] = search_query.strip()
    if st.session_state.seed_video_id:
        link_params["seed"] = st.session_state.seed_video_id
    card_href = "?" + urllib.parse.urlencode(link_params)

    with cols[i % 3]:
        # Entire card (thumbnail + play overlay + title + channel info) is directly clickable like YouTube
        st.markdown(
            f"""
            <a class="card-link" href="{card_href}" target="_self">
                <div class="vault-card">
                    <div class="thumb-stage">
                        <img src="{row['thumbnail']}" loading="lazy" />
                        <div class="play-overlay"><div class="play-circle">▶</div></div>
                        <div class="badge-row">
                            <span class="outlier-badge">⚡ {row['outlier_ratio']}x AVG</span>
                            <span class="gem-badge">💎 {row['like_ratio']}%</span>
                        </div>
                        <div class="dur-tag">{format_duration(row['duration_min'])}</div>
                    </div>
                    <div class="card-body">
                        <div class="card-title" title="{safe_title}">{safe_title}</div>
                        <div class="card-pitch">{safe_pitch}</div>
                        <div class="channel-strip">
                            <img class="channel-avatar" src="{avatar}" loading="lazy" />
                            <div style="overflow:hidden;">
                                <div class="channel-info"><b>{safe_channel}</b></div>
                                <div class="channel-stats">{format_views(row['views'])} views (med {format_views(row['channel_median_views'])}) • {row['release_year']}{silent_str}</div>
                            </div>
                        </div>
                    </div>
                </div>
            </a>
            """,
            unsafe_allow_html=True,
        )

        a1, a2, a3 = st.columns([1.2, 1.3, 0.9], gap="small")
        with a1:
            st.link_button("↗ YouTube", f"https://www.youtube.com/watch?v={vid}", use_container_width=True)
        with a2:
            if st.button("✨ Similar", key=f"sim_{vid}", use_container_width=True):
                clear_watch_param()
                st.session_state.seed_video_id = vid
                st.session_state.page = 1
                st.rerun()
        with a3:
            is_saved = vid in st.session_state.watchlist
            if st.button("✓" if is_saved else "+ Save", key=f"save_{vid}", use_container_width=True):
                if is_saved:
                    st.session_state.watchlist.remove(vid)
                else:
                    st.session_state.watchlist.append(vid)
                st.rerun()

# --- Footer Pagination ---
st.markdown("<br/>", unsafe_allow_html=True)
p1, p2, p3 = st.columns([1, 2, 1])
with p1:
    if st.button("← Prev", disabled=(st.session_state.page <= 1), use_container_width=True):
        clear_watch_param()
        st.session_state.page -= 1
        st.rerun()
with p2:
    st.markdown(
        f"<div style='text-align:center; padding-top:6px; font-family:JetBrains Mono,monospace; font-size:0.82rem; color:#9ca3af;'>"
        f"PAGE {st.session_state.page} / {total_pages} • {len(ranked):,} INDEXED EPISODES</div>",
        unsafe_allow_html=True,
    )
with p3:
    if st.button("Next →", disabled=(st.session_state.page >= total_pages), use_container_width=True):
        clear_watch_param()
        st.session_state.page += 1
        st.rerun()
