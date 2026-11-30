import os
import pandas as pd
import plotly.express as px
import streamlit as st
from collector import index_channels

st.set_page_config(
    page_title="Deep Cut — Underrated Episode Vault",
    page_icon="📻",
    layout="wide",
)

# --- Custom Styling for Episode Cards ---
st.markdown(
    """
    <style>
    .badge-outlier {
        background-color: #ff4b4b22;
        color: #ff6b6b;
        border: 1px solid #ff4b4b55;
        padding: 3px 9px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 6px;
    }
    .badge-gem {
        background-color: #00c89622;
        color: #00d49f;
        border: 1px solid #00c89655;
        padding: 3px 9px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
        margin-right: 6px;
    }
    .badge-ghost {
        background-color: #8b949e22;
        color: #c9d1d9;
        border: 1px solid #8b949e55;
        padding: 3px 9px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-block;
    }
    .pitch-text {
        color: #9ba3af;
        font-size: 0.9rem;
        line-height: 1.45;
        margin-top: 8px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_fallback_data() -> pd.DataFrame:
    """Built-in starter dataset so the app runs immediately before indexing."""
    sample = [
        {
            "video_id": "aircAruvnKk",
            "channel_id": "UCYO_jab_esuFRV4b17AJtAw",
            "channel_title": "3Blue1Brown",
            "channel_subs": 6800000,
            "channel_median_views": 1800000,
            "days_channel_silent": 14,
            "title": "But what is a neural network? | Deep learning chapter 1",
            "release_year": 2017,
            "duration_min": 19.2,
            "views": 19200000,
            "likes": 470000,
            "comments": 16400,
            "like_ratio": 2.45,
            "outlier_ratio": 10.67,
            "deep_cut_score": 118.4,
            "tags": "math, neural networks, deep learning, AI",
            "pitch": "A visual, intuition-first breakdown of how multi-layer perceptrons learn to recognize handwritten digits without dense textbook jargon.",
            "url": "https://www.youtube.com/watch?v=aircAruvnKk",
        },
        {
            "video_id": "kPRA0W1kECg",
            "channel_id": "UC9-y-6csu5WGm29I7JiwpnA",
            "channel_title": "Computerphile",
            "channel_subs": 2500000,
            "channel_median_views": 140000,
            "days_channel_silent": 5,
            "title": "The Art of Code - Dylan Beattie",
            "release_year": 2020,
            "duration_min": 60.4,
            "views": 1850000,
            "likes": 62000,
            "comments": 2900,
            "like_ratio": 3.35,
            "outlier_ratio": 13.21,
            "deep_cut_score": 152.0,
            "tags": "programming, software history, esoteric code, talk",
            "pitch": "An entertaining deep dive into the weirdest programming languages, quines, and why software engineering is closer to art than math.",
            "url": "https://www.youtube.com/watch?v=kPRA0W1kECg",
        },
        {
            "video_id": "tlS5PkjpUM0",
            "channel_id": "UC6nSFpj9HTCZ5t-N3Rm3-HA",
            "channel_title": "Vsauce",
            "channel_subs": 22000000,
            "channel_median_views": 6500000,
            "days_channel_silent": 810,
            "title": "The Banach-Tarski Paradox",
            "release_year": 2015,
            "duration_min": 24.3,
            "views": 44000000,
            "likes": 1150000,
            "comments": 58000,
            "like_ratio": 2.61,
            "outlier_ratio": 6.77,
            "deep_cut_score": 82.5,
            "tags": "infinity, mathematics, paradox, science",
            "pitch": "How rigorous set theory allows you to mathematically decompose one solid sphere and reassemble it into two identical spheres of the exact same size.",
            "url": "https://www.youtube.com/watch?v=tlS5PkjpUM0",
        },
        {
            "video_id": "Ks-_Mh1QhMc",
            "channel_id": "UCAuUUnT6oDeKwE6v1NGQxug",
            "channel_title": "TED",
            "channel_subs": 25000000,
            "channel_median_views": 95000,
            "days_channel_silent": 1,
            "title": "Your body language may shape who you are | Amy Cuddy",
            "release_year": 2012,
            "duration_min": 21.0,
            "views": 25000000,
            "likes": 430000,
            "comments": 14000,
            "like_ratio": 1.72,
            "outlier_ratio": 263.1,
            "deep_cut_score": 210.5,
            "tags": "psychology, communication, talk, career",
            "pitch": "One of the most-watched talks in the archive—exploring how posture and nonverbal cues affect confidence under pressure.",
            "url": "https://www.youtube.com/watch?v=Ks-_Mh1QhMc",
        },
        {
            "video_id": "zNzzGug2BYU",
            "channel_id": "UC_dormant_indie_01",
            "channel_title": "Forgotten Systems Archive",
            "channel_subs": 18400,
            "channel_median_views": 4200,
            "days_channel_silent": 1140,
            "title": "Inside the 1989 Cold War Submarine Cable Tap",
            "release_year": 2022,
            "duration_min": 38.5,
            "views": 19500,
            "likes": 1680,
            "comments": 210,
            "like_ratio": 8.62,
            "outlier_ratio": 4.64,
            "deep_cut_score": 94.8,
            "tags": "history, cold war, engineering, documentary",
            "pitch": "A quiet, meticulously researched documentary on Operation Ivy Bells and the engineers who tapped undersea communications in the Sea of Okhotsk.",
            "url": "https://www.youtube.com/watch?v=zNzzGug2BYU",
        },
    ]
    return pd.DataFrame(sample)


@st.cache_data(ttl=3600)
def load_episodes() -> tuple[pd.DataFrame, bool]:
    if os.path.exists("episodes.parquet"):
        return pd.read_parquet("episodes.parquet"), False
    return get_fallback_data(), True


# --- Session State Init ---
if "watchlist" not in st.session_state:
    st.session_state.watchlist = []
if "live_episodes" not in st.session_state:
    st.session_state.live_episodes = pd.DataFrame()

base_df, is_demo = load_episodes()
df = pd.concat([base_df, st.session_state.live_episodes], ignore_index=True).drop_duplicates(subset=["video_id"])

# --- Header ---
st.title("📻 Deep Cut")
st.caption("Uncover underrated episodes, accidental masterpieces, and dormant channel vaults buried by the algorithm.")

if is_demo:
    st.info(
        "Showing built-in sample vault. Run `python collector.py` with your `YOUTUBE_API_KEY` to generate your full `episodes.parquet` catalog—or scan any Channel ID in the sidebar.",
        icon="💡",
    )

# --- Top Discovery Mode Selector ---
mode = st.segmented_control(
    "Discovery Mode",
    options=[
        "🔥 All Hidden Gems",
        "🚀 Accidental Masterpieces (Outliers)",
        "💎 Overlooked Gems (High Like Ratio)",
        "🪦 Ghost Vault (Dormant Channels)",
    ],
    default="🔥 All Hidden Gems",
)

# --- Sidebar Filters & Live Channel Scanner ---
with st.sidebar:
    st.header("🎛️ Tune the Signal")

    search_query = st.text_input("Keyword or Topic", placeholder="e.g. history, AI, math, documentary...")

    duration_range = st.slider(
        "Episode Length (minutes)",
        min_value=3,
        max_value=180,
        value=(10, 90),
        help="Filter for commute-length episodes or long-form deep dives.",
    )

    min_outlier = st.slider(
        "Minimum Outlier Multiplier (vs Channel Median)",
        min_value=1.0,
        max_value=15.0,
        value=2.0,
        step=0.5,
    )

    min_like_ratio = st.slider(
        "Minimum Like-to-View Ratio (%)",
        min_value=0.0,
        max_value=10.0,
        value=1.5,
        step=0.25,
    )

    max_views = st.selectbox(
        "Visibility Ceiling (Max Views)",
        options=["Any", "Under 50K (True Underground)", "Under 250K", "Under 1M"],
        index=0,
    )

    st.divider()
    st.subheader("🔍 Scan Any Channel Live")
    st.caption("Costs ~3–6 YouTube quota units per lookup.")
    api_key_input = st.text_input("YouTube API Key", value=os.getenv("YOUTUBE_API_KEY", ""), type="password")
    custom_cid = st.text_input("Channel ID (starts with UC...)", placeholder="UCYO_jab_esuFRV4b17AJtAw")

    if st.button("Scan Channel", use_container_width=True):
        if not api_key_input or not custom_cid.strip().startswith("UC"):
            st.error("Provide a valid YouTube API key and a Channel ID starting with 'UC'.")
        else:
            with st.spinner("Fetching channel baseline & scanning episodes..."):
                try:
                    new_df = index_channels([custom_cid.strip()], api_key_input, max_videos_per_channel=100)
                    if new_df.empty:
                        st.warning("No long-form episodes found on that channel.")
                    else:
                        st.session_state.live_episodes = pd.concat(
                            [st.session_state.live_episodes, new_df], ignore_index=True
                        ).drop_duplicates(subset=["video_id"])
                        st.success(f"Added {len(new_df)} episodes from {new_df.iloc[0]['channel_title']}!")
                        st.rerun()
                except Exception as exc:
                    st.error(f"API error: {exc}")

    if st.session_state.watchlist:
        st.divider()
        st.subheader(f"📌 Saved Queue ({len(st.session_state.watchlist)})")
        for item in st.session_state.watchlist:
            st.markdown(f"- [{item['title'][:45]}...]({item['url']})")
        if st.button("Clear Queue", use_container_width=True):
            st.session_state.watchlist = []
            st.rerun()

# --- Apply Filters ---
filtered = df.copy()
filtered = filtered[
    (filtered["duration_min"] >= duration_range[0])
    & (filtered["duration_min"] <= duration_range[1])
    & (filtered["outlier_ratio"] >= min_outlier)
    & (filtered["like_ratio"] >= min_like_ratio)
]

if max_views == "Under 50K (True Underground)":
    filtered = filtered[filtered["views"] < 50_000]
elif max_views == "Under 250K":
    filtered = filtered[filtered["views"] < 250_000]
elif max_views == "Under 1M":
    filtered = filtered[filtered["views"] < 1_000_000]

if search_query.strip():
    q = search_query.strip().lower()
    filtered = filtered[
        filtered["title"].str.lower().str.contains(q, na=False)
        | filtered["pitch"].str.lower().str.contains(q, na=False)
        | filtered["tags"].str.lower().str.contains(q, na=False)
        | filtered["channel_title"].str.lower().str.contains(q, na=False)
    ]

# Apply Discovery Mode rules
if mode == "🚀 Accidental Masterpieces (Outliers)":
    filtered = filtered[filtered["outlier_ratio"] >= 4.0].sort_values("outlier_ratio", ascending=False)
elif mode == "💎 Overlooked Gems (High Like Ratio)":
    filtered = filtered[filtered["like_ratio"] >= 3.0].sort_values("like_ratio", ascending=False)
elif mode == "🪦 Ghost Vault (Dormant Channels)":
    filtered = filtered[filtered["days_channel_silent"] >= 365].sort_values("deep_cut_score", ascending=False)
else:
    filtered = filtered.sort_values("deep_cut_score", ascending=False)

# --- Summary Metrics ---
m1, m2, m3, m4 = st.columns(4)
m1.metric("Matching Episodes", len(filtered))
m2.metric("Channels Indexed", filtered["channel_id"].nunique() if not filtered.empty else 0)
m3.metric("Avg Outlier Boost", f"{filtered['outlier_ratio'].mean():.1f}x" if not filtered.empty else "0x")
m4.metric("Avg Like Ratio", f"{filtered['like_ratio'].mean():.2f}%" if not filtered.empty else "0%")

st.divider()

# --- Main Tabs: Card Feed vs Outlier Scatter Map ---
tab_feed, tab_map = st.tabs(["🎬 Episode Vault", "📈 Outlier Radar Map"])

with tab_feed:
    if filtered.empty:
        st.warning("No episodes match your current filters. Try lowering the Outlier Multiplier or Like Ratio slider.")
    else:
        cols = st.columns(2, gap="large")
        for idx, (_, row) in enumerate(filtered.head(20).iterrows()):
            with cols[idx % 2]:
                with st.container(border=True):
                    # Badges showing WHY the episode surfaced
                    badges_html = f'<span class="badge-outlier">🔥 {row["outlier_ratio"]}x Channel Avg</span>'
                    badges_html += f'<span class="badge-gem">💎 {row["like_ratio"]}% Likes</span>'
                    if row["days_channel_silent"] >= 365:
                        years = round(row["days_channel_silent"] / 365, 1)
                        badges_html += f'<span class="badge-ghost">🪦 Silent {years}y</span>'

                    st.markdown(badges_html, unsafe_allow_html=True)
                    st.subheader(row["title"])
                    st.caption(
                        f"**{row['channel_title']}** • {int(row['duration_min'])} mins • "
                        f"{row['release_year']} • {row['views']:,} views (channel median: {row['channel_median_views']:,})"
                    )

                    # Playable video directly inside Streamlit
                    st.video(row["url"])

                    if row["pitch"]:
                        st.markdown(f'<div class="pitch-text">{row["pitch"]}</div>', unsafe_allow_html=True)

                    b_col1, b_col2 = st.columns([1, 1])
                    with b_col1:
                        if st.button("📌 Save to Queue", key=f"save_{row['video_id']}", use_container_width=True):
                            if not any(x["video_id"] == row["video_id"] for x in st.session_state.watchlist):
                                st.session_state.watchlist.append(
                                    {"video_id": row["video_id"], "title": row["title"], "url": row["url"]}
                                )
                                st.toast("Added to your queue!")
                    with b_col2:
                        st.link_button("Open on YouTube ↗", row["url"], use_container_width=True)

with tab_map:
    if filtered.empty:
        st.info("Adjust filters to plot episodes on the radar map.")
    else:
        fig = px.scatter(
            filtered,
            x="channel_median_views",
            y="outlier_ratio",
            size="duration_min",
            color="like_ratio",
            hover_name="title",
            hover_data={
                "channel_title": True,
                "views": ":,",
                "duration_min": True,
                "release_year": True,
            },
            log_x=True,
            labels={
                "channel_median_views": "Channel Baseline Views (Log Scale)",
                "outlier_ratio": "Outlier Multiplier (x Channel Median)",
                "like_ratio": "Like Ratio (%)",
                "duration_min": "Length (mins)",
            },
            title="Channel Baseline vs. Episode Breakout Performance",
            color_continuous_scale="Tealgrn",
        )
        fig.update_layout(height=550)
        st.plotly_chart(fig, use_container_width=True)
