import os
import html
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

# --- Aggressive Chrome Removal & Custom Cinema-Vault Design System ---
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
        --border-glow: rgba(16, 185, 129, 0.45);
        --accent-emerald: #10b981;
        --accent-amber: #f59e0b;
        --text-primary: #f3f4f6;
        --text-muted: #9ca3af;
    }

    /* Hide default Streamlit header, footer, deploy button, and decoration */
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

    /* Custom Brand Masthead */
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

    /* Search Input Styling */
    div[data-testid="stTextInput"] input {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        border-radius: 12px !important;
        color: #fff !important;
        padding: 0.7rem 1rem !important;
        font-size: 0.95rem !important;
        transition: all 0.2s ease;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: var(--accent-emerald) !important;
        box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.15) !important;
    }

    /* Pill Radio / Segmented Vibe Bar */
    div[data-testid="stPills"] button {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        color: var(--text-muted) !important;
        border-radius: 999px !important;
        font-size: 0.82rem !important;
        font-weight: 600 !important;
        padding: 0.35rem 0.9rem !important;
        transition: all 0.18s ease !important;
    }
    div[data-testid="stPills"] button:hover {
        border-color: rgba(255,255,255,0.25) !important;
        color: #fff !important;
    }
    div[data-testid="stPills"] button[aria-checked="true"],
    div[data-testid="stPills"] button[kind="pillsActive"] {
        background: rgba(16, 185, 129, 0.16) !important;
        border-color: var(--accent-emerald) !important;
        color: #6ee7b7 !important;
    }

    /* Custom Video Card */
    .vault-card {
        background: var(--bg-card);
        border: 1px solid var(--border-subtle);
        border-radius: 16px;
        overflow: hidden;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        margin-bottom: 0.55rem;
    }
    .vault-card:hover {
        transform: translateY(-4px);
        border-color: var(--border-glow);
        box-shadow: 0 14px 30px -10px rgba(0, 0, 0, 0.75);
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
    .vault-card:hover .thumb-stage img {
        transform: scale(1.04);
    }
    .thumb-gradient {
        position: absolute;
        inset: 0;
        background: linear-gradient(180deg, rgba(0,0,0,0.35) 0%, transparent 45%, rgba(7,8,11,0.92) 100%);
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
    }
    .gem-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 9px;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.92);
        color: #022c22;
        backdrop-filter: blur(6px);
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
        background: rgba(0, 0, 0, 0.82);
        border: 1px solid rgba(255,255,255,0.14);
        color: #f9fafb;
        padding: 2px 7px;
        border-radius: 6px;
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

    /* Sleek Action Buttons Below Card */
    div[data-testid="stButton"] button {
        background: var(--bg-surface) !important;
        border: 1px solid var(--border-subtle) !important;
        color: #e5e7eb !important;
        border-radius: 10px !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        padding: 0.4rem 0.6rem !important;
        transition: all 0.16s ease !important;
    }
    div[data-testid="stButton"] button:hover {
        border-color: var(--accent-emerald) !important;
        color: #6ee7b7 !important;
        background: rgba(16, 185, 129, 0.08) !important;
    }

    /* Cinema Theater Box */
    .theater-banner {
        background: linear-gradient(90deg, rgba(16,185,129,0.12), rgba(19,22,31,0.95));
        border: 1px solid var(--border-glow);
        border-radius: 14px;
        padding: 12px 18px;
        margin-bottom: 12px;
        display: flex;
        justify-content: space-between;
        align-items: center;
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

# --- Session State ---
for k, default in {
    "playing_id": None,
    "page": 1,
    "seed_video_id": None,
    "watchlist": [],
}.items():
    if k not in st.session_state:
        st.session_state[k] = default

# --- Masthead Bar ---
st.markdown(
    f"""
    <div class="masthead">
        <div class="brand-lockup">
            <div class="live-dot"></div>
            <div class="brand-title">DEAD AIR // VAULT</div>
            <div class="brand-sub">{len(df):,} GEMS • {df['channel_id'].nunique():,} CREATORS</div>
        </div>
        <div class="brand-sub">BAYESIAN OUTLIER DISCOVERY ENGINE</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Search, Surprise & Filter Popover Bar ---
s1, s2, s3, s4 = st.columns([4.2, 1.1, 1.1, 1.0], gap="small")
with s1:
    search_query = st.text_input(
        "Search Vault",
        placeholder="Search forgotten history, distributed systems, cold war, film essays, architecture...",
        label_visibility="collapsed",
        key="main_search_input",
    )
with s2:
    if st.button("🎲 Surprise", use_container_width=True):
        pick = df.head(min(350, len(df))).sample(1).iloc[0]
        st.session_state.seed_video_id = pick["video_id"]
        st.session_state.playing_id = pick["video_id"]
        st.session_state.page = 1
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
                st.markdown(f"**[{srow['title'][:48]}...](https://www.youtube.com/watch?v={srow['video_id']})**")
                st.caption(f"{srow['channel_title']} • {format_duration(srow['duration_min'])}")
            if st.button("Clear Saved", use_container_width=True):
                st.session_state.watchlist = []
                st.rerun()

# --- Crisp Non-Truncated Category Pills ---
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

# --- Cinema Theater Stage (Expands Full-Width When Playing) ---
if st.session_state.playing_id:
    playing_rows = df[df["video_id"] == st.session_state.playing_id]
    if not playing_rows.empty:
        prow = playing_rows.iloc[0]
        t_left, t_right = st.columns([5, 1])
        with t_left:
            st.markdown(
                f"""
                <div class="theater-banner">
                    <div>
                        <div style="font-size:0.75rem; color:#10b981; font-family:'JetBrains Mono',monospace;">NOW SCREENING // {html.escape(prow['channel_title']).upper()}</div>
                        <div style="font-size:1.1rem; font-weight:700; color:#fff;">{html.escape(prow['title'])}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with t_right:
            st.write("")
            if st.button("✕ Close Theater", use_container_width=True):
                st.session_state.playing_id = None
                st.rerun()

        v_col, info_col = st.columns([2.3, 1], gap="large")
        with v_col:
            st.video(f"https://www.youtube.com/watch?v={prow['video_id']}")
        with info_col:
            st.markdown(f"#### {prow['channel_title']}")
            st.caption(
                f"{format_views(prow['views'])} views (Channel median: {format_views(prow['channel_median_views'])}) • "
                f"{prow['outlier_ratio']}x breakout • {prow['like_ratio']}% Bayesian like score"
            )
            st.write(prow["pitch"] or "No description summary indexed.")
            if st.button("✨ Find More Like This", key="theater_similar", use_container_width=True):
                st.session_state.seed_video_id = prow["video_id"]
                st.session_state.page = 1
                st.rerun()
        st.divider()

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

# --- 3-Column Cinema Grid ---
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

    with cols[i % 3]:
        st.markdown(
            f"""
            <div class="vault-card">
                <div class="thumb-stage">
                    <img src="{row['thumbnail']}" loading="lazy" />
                    <div class="thumb-gradient"></div>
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
            """,
            unsafe_allow_html=True,
        )

        a1, a2, a3 = st.columns([1.3, 1.3, 0.9], gap="small")
        with a1:
            if st.button("▶ Watch", key=f"watch_{vid}", use_container_width=True):
                st.session_state.playing_id = vid
                st.rerun()
        with a2:
            if st.button("✨ Similar", key=f"sim_{vid}", use_container_width=True):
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
        st.session_state.page += 1
        st.rerun()
