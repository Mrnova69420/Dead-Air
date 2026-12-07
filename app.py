import os
import re
import gc
import html
import random
import pyarrow.parquet as pq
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
    --bg-base: #0b0c0e;
    --bg-surface: #13151a;
    --bg-elevated: #1b1e25;
    --border-subtle: rgba(255, 248, 238, 0.075);
    --border-strong: rgba(255, 248, 238, 0.16);
    --text-primary: #f4f1ea;
    --text-secondary: #a6abb6;
    --text-muted: #6c727f;
    --accent-amber: #e68a45;
    --accent-amber-soft: #f0a365;
    --accent-amber-dim: rgba(230, 138, 69, 0.14);
    --accent-emerald: #34d399;
}

@keyframes cardFadeUp {
    0% { opacity: 0; transform: translateY(10px) scale(0.99); }
    100% { opacity: 1; transform: translateY(0) scale(1); }
}

@keyframes pulseRing {
    0% { box-shadow: 0 0 0 0 rgba(230, 138, 69, 0.65); }
    70% { box-shadow: 0 0 0 7px rgba(230, 138, 69, 0); }
    100% { box-shadow: 0 0 0 0 rgba(230, 138, 69, 0); }
}

.stApp {
    background:
        radial-gradient(ellipse 80% 45% at 50% -10%, rgba(230, 138, 69, 0.085), transparent 70%),
        radial-gradient(ellipse 50% 40% at 85% 20%, rgba(96, 165, 250, 0.035), transparent 65%),
        var(--bg-base);
    color: var(--text-primary);
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

#MainMenu, footer, header, [data-testid="stToolbar"], [data-testid="stStatusWidget"] {
    visibility: hidden !important;
    height: 0 !important;
}

.block-container {
    max-width: 1320px !important;
    padding-top: 1.65rem !important;
    padding-bottom: 4rem !important;
}

/* Masthead */
.masthead {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1rem;
    padding-bottom: 1.2rem;
    border-bottom: 1px solid var(--border-subtle);
    margin-bottom: 1.4rem;
}
.brand-group {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}
.brand-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 2.4rem;
    font-weight: 500;
    letter-spacing: -0.025em;
    color: var(--text-primary);
    line-height: 1;
    text-shadow: 0 2px 24px rgba(230, 138, 69, 0.16);
}
.brand-dot {
    color: var(--accent-amber);
}
.on-air-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--accent-amber-soft);
    background: var(--accent-amber-dim);
    border: 1px solid rgba(230, 138, 69, 0.34);
    padding: 0.26rem 0.65rem;
    border-radius: 999px;
}
.pulse-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent-amber);
    animation: pulseRing 2.2s infinite;
}
.masthead-meta {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.73rem;
    color: var(--text-secondary);
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.85rem;
}
.masthead-meta span strong {
    color: var(--text-primary);
    font-weight: 500;
}

/* Search Input */
.stTextInput > div > div > input {
    background-color: rgba(19, 21, 26, 0.88) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
    font-size: 0.96rem !important;
    padding: 0.76rem 1.1rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease, background-color 0.2s ease;
}
.stTextInput > div > div > input:hover {
    border-color: rgba(255, 248, 238, 0.26) !important;
}
.stTextInput > div > div > input:focus {
    background-color: var(--bg-surface) !important;
    border-color: var(--accent-amber) !important;
    box-shadow: 0 0 0 3px rgba(230, 138, 69, 0.18), 0 8px 24px rgba(0, 0, 0, 0.35) !important;
}
.stTextInput > div > div > input::placeholder {
    color: var(--text-muted) !important;
}

/* Topic Pills */
div[data-testid="stPills"] button {
    background-color: rgba(19, 21, 26, 0.82) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-secondary) !important;
    border-radius: 999px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 0.34rem 0.95rem !important;
    transition: transform 0.14s cubic-bezier(0.22, 1, 0.36, 1), background-color 0.18s ease, border-color 0.18s ease, color 0.18s ease !important;
}
div[data-testid="stPills"] button:hover {
    border-color: var(--border-strong) !important;
    color: var(--text-primary) !important;
    background-color: var(--bg-elevated) !important;
    transform: translateY(-1px);
}
div[data-testid="stPills"] button:active {
    transform: scale(0.95) !important;
}
div[data-testid="stPills"] button[aria-pressed="true"] {
    background-color: var(--accent-amber-dim) !important;
    border-color: var(--accent-amber) !important;
    color: var(--accent-amber-soft) !important;
    box-shadow: 0 0 16px rgba(230, 138, 69, 0.16);
}

/* Tactile Spring Buttons */
.stButton > button, [data-testid="stPopover"] > button {
    background: linear-gradient(180deg, rgba(28, 31, 38, 0.92) 0%, rgba(19, 21, 26, 0.96) 100%) !important;
    border: 1px solid var(--border-subtle) !important;
    color: var(--text-primary) !important;
    border-radius: 10px !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.25), inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
    transition: transform 0.13s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.18s ease, background 0.18s ease, box-shadow 0.18s ease !important;
}
.stButton > button:hover, [data-testid="stPopover"] > button:hover {
    background: linear-gradient(180deg, rgba(36, 40, 49, 0.98) 0%, rgba(24, 27, 34, 0.98) 100%) !important;
    border-color: rgba(230, 138, 69, 0.45) !important;
    color: #fffaf3 !important;
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.36), 0 0 14px rgba(230, 138, 69, 0.12) !important;
}
.stButton > button:active, [data-testid="stPopover"] > button:active {
    transform: scale(0.95) translateY(0px) !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.4) !important;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(180deg, #e8914f 0%, #d47632 100%) !important;
    border-color: #f0a365 !important;
    color: #0c0d0f !important;
    font-weight: 600 !important;
}

/* Section Headers */
.section-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 1.5rem 0 0.95rem 0;
}
.section-title {
    font-family: 'Newsreader', Georgia, serif;
    font-size: 1.52rem;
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

/* Episode Cards */
.ep-card {
    background: linear-gradient(180deg, #15181e 0%, #111318 100%);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.28);
    transition: transform 0.24s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.24s ease, box-shadow 0.24s ease;
    margin-bottom: 0.55rem;
    animation: cardFadeUp 0.36s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.ep-card:hover {
    transform: translateY(-4px);
    border-color: rgba(230, 138, 69, 0.38);
    box-shadow: 0 14px 32px rgba(0, 0, 0, 0.48), 0 0 24px rgba(230, 138, 69, 0.08);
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
    transition: transform 0.45s cubic-bezier(0.22, 1, 0.36, 1), filter 0.3s ease;
}
.ep-card:hover .ep-thumb-wrap img {
    transform: scale(1.035);
    filter: brightness(1.05);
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
    color: var(--accent-amber-soft);
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 500;
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid rgba(230, 138, 69, 0.42);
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
    font-size: 1.13rem;
    font-weight: 500;
    line-height: 1.32;
    color: var(--text-primary);
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
    min-height: 2.95rem;
    margin-bottom: 0.45rem;
    transition: color 0.2s ease;
}
.ep-card:hover .ep-title {
    color: #fff8ee;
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
if "welcome_shown" not in st.session_state:
    st.session_state.welcome_shown = False
if "show_analytics" not in st.session_state:
    st.session_state.show_analytics = False
if "curation_seed" not in st.session_state:
    st.session_state.curation_seed = random.randint(1, 9_999_999)

QP_KEY_TO_CHANNEL = {
    "All": "All",
    "science": "Science & Math",
    "history": "History & Culture",
    "society": "Society & Design",
    "tech": "Tech & AI",
    "cinema": "Cinema & Music",
    "games": "Gaming",
    "space": "Space & Cosmos",
    "podcasts": "Podcasts & Talks",
}
CHANNEL_TO_QP_KEY = {v: k for k, v in QP_KEY_TO_CHANNEL.items()}

CHANNELS = {
    "All": None,
    "Science & Math": [
        r"\bphysics\b", r"\bquantum\b", r"\bmathematics\b", r"\bmath\b",
        r"\bcalculus\b", r"\bgeometry\b", r"\bbiology\b", r"\bchemistry\b",
        r"\bevolution(?:ary)?\b", r"\bneuroscience\b", r"\bthermodynamics\b",
        r"\brelativity\b", r"\bgenetics\b", r"\bparticle\b", r"\bperiodic\s*table\b",
        r"шинжлэх\s*ухаан", r"физик", r"математик", r"биологи", r"хими\b",
        r"тархи", r"эрдэмт", r"туршилт"
    ],
    "History & Culture": [
        r"\bhistory\b", r"\bhistorical\b", r"\bancient\b", r"\bworld\s*war\b",
        r"\bempire\b", r"\bcivilization\b", r"\barchaeology\b", r"\bdynasty\b",
        r"\bmedieval\b", r"\bmythology\b", r"\broman\s*empire\b", r"\bcold\s*war\b",
        r"\bbronze\s*age\b", r"\bcolonial\b", r"\bmonarchy\b",
        r"түүх", r"эртний", r"эзэнт\s*гүрэн", r"чингис", r"археологи", r"өв\s*соёл",
        r"дайны", r"\btuuh\b", r"\bchinggis\b"
    ],
    "Society & Design": [
        r"\barchitecture\b", r"\burbanism\b", r"\beconomics\b", r"\bpsychology\b",
        r"\bphilosophy\b", r"\bsociology\b", r"\bdesign\b", r"\bcity\s*planning\b",
        r"\bcapitalism\b", r"\bhuman\s*nature\b", r"\bculture\b", r"\bmeaning\s*of\b",
        r"\bwasted\s*youth\b", r"\bmodern\s*life\b", r"\bidentity\b",
        r"сэтгэл\s*зүй", r"философи", r"архитектур", r"эдийн\s*засаг", r"нийгэм", r"соёл"
    ],
    "Tech & AI": [
        r"\bcomputer\s*science\b", r"\bsoftware\b", r"\balgorithm(?:s)?\b",
        r"\blinux\b", r"\bprogramming\b", r"\bcybersecurity\b", r"\bsemiconductor(?:s)?\b",
        r"\bartificial\s*intelligence\b", r"\bmachine\s*learning\b", r"\bneural\s*network(?:s)?\b",
        r"\bopenai\b", r"\bllm(?:s)?\b", r"\bcoding\b", r"\boperating\s*system\b",
        r"\bopen\s*source\b", r"\btransistor(?:s)?\b", r"\bprocessor(?:s)?\b",
        r"технологи", r"программ", r"програмчлал", r"компьютер",
        r"хиймэл\s*оюун", r"цахим", r"\btehnologi\b"
    ],
    "Cinema & Music": [
        r"\bfilm(?:s|making)?\b", r"\bcinema\b", r"\bcinematography\b", r"\bscreenplay\b",
        r"\banimation\b", r"\bmusic\s*theory\b", r"\bsoundtrack\b", r"\bcomposer\b",
        r"\bdirecting\b", r"\bmovie\s*essay\b", r"\bfilmmaker\b", r"\bdiscography\b",
        r"кино", r"урлаг", r"хөгжим", r"найруулагч", r"уран\s*бүтээл",
        r"анимейшн", r"\bkino\b", r"\bhugjim\b", r"\burlag\b"
    ],
    "Gaming": [
        r"\bvideo\s*game(?:s)?\b", r"\bgaming\b", r"\bgame\s*design\b", r"\blevel\s*design\b",
        r"\bnintendo\b", r"\brpg\b", r"\bspeedrun(?:s|ning)?\b", r"\besports\b",
        r"\bplaystation\b", r"\bxbox\b", r"\bpokemon\b", r"\bminecraft\b", r"\bzelda\b",
        r"\bgameplay\b", r"\bsteam\b", r"\bdark\s*souls\b",
        r"тоглоом", r"и-спорт", r"цахим\s*спорт", r"гейм", r"\btogloom\b"
    ],
    "Space & Cosmos": [
        r"\bnasa\b", r"\brocket(?:s|ry)?\b", r"\bastronomy\b", r"\bastrophysics\b",
        r"\btelescope\b", r"\bexoplanet(?:s)?\b", r"\bapollo\b", r"\bspacecraft\b",
        r"\bblack\s*hole(?:s)?\b", r"\bsupernova\b", r"\bgalaxy\b", r"\bgalaxies\b",
        r"\bcosmos\b", r"\bcosmol(?:ogy|ogical)\b", r"\bsolar\s*system\b", r"\bouter\s*space\b",
        r"\bspacex\b", r"\bstarship\b", r"\bjames\s*webb\b", r"\bmars\s*rover\b",
        r"\borbital\b", r"\bcosmologist\b", r"\bnebula\b", r"\bmoon\s*landing\b",
        r"сансар", r"од\s*орон", r"гариг", r"пуужин", r"огторгуй", r"\bsansar\b"
    ],
    "Podcasts & Talks": [
        r"\bpodcast(?:s)?\b", r"\binterview(?:s|ed)?\b", r"\bconversation\s+with\b",
        r"\broundtable\b", r"\bfull\s*episode\b", r"\bpodcast\s*episode\b",
        r"подкаст", r"ярилцлага", r"дугаар", r"зочин", r"хэлэлцүүлэг",
        r"\bpodkast\b", r"\byriltslaga\b", r"\byariltslaga\b", r"\bdugaar\b"
    ],
}

GAMING_NOISE_RE = re.compile(
    r"\b(?:pokemon|minecraft|fortnite|roblox|valorant|elden\s*ring|zelda|mario|nintendo|playstation|xbox|speedrun|playthrough|walkthrough|wtf\s*moments|gameplay|s\d+e\d+)\b",
    re.IGNORECASE,
)
VLOG_PRANK_NOISE_RE = re.compile(
    r"\b(?:gave\s*away|giveaway|prank(?:s|ed)?|challenge|mukbang|reacts\s*to|reaction|impaulsive|logan\s*paul|mrbeast|tattoo)\b",
    re.IGNORECASE,
)

CATEGORY_EXCLUSIONS = {
    "Science & Math": re.compile(f"{GAMING_NOISE_RE.pattern}|{VLOG_PRANK_NOISE_RE.pattern}", re.IGNORECASE),
    "History & Culture": re.compile(f"{GAMING_NOISE_RE.pattern}|{VLOG_PRANK_NOISE_RE.pattern}", re.IGNORECASE),
    "Society & Design": GAMING_NOISE_RE,
    "Tech & AI": re.compile(f"{GAMING_NOISE_RE.pattern}|{VLOG_PRANK_NOISE_RE.pattern}", re.IGNORECASE),
    "Space & Cosmos": re.compile(f"{GAMING_NOISE_RE.pattern}|{VLOG_PRANK_NOISE_RE.pattern}", re.IGNORECASE),
}

COMPILED_CHANNEL_PATTERNS = {
    ch_name: re.compile("|".join(kws), re.IGNORECASE) if kws else None
    for ch_name, kws in CHANNELS.items()
}

BLOCKED_COUNTRIES = {"RU", "KZ", "KG", "UA", "BY", "UZ", "TJ"}
MN_SIGNAL_RE = re.compile(
    r"[ӨөҮү]|(?:\+976\b|\.mn(?:/|\b|\s))|\b(?:yu\s+baina|sain\s+bainuu|baina\s+uu|tuhai|dugaar|yriltslaga|yariltslaga|mongolchuud|ulaanbaatar|zaluus|amidral|hugjim|bidnii|minii|tanii)\b|"
    r"(?:^|[^а-яөүёa-z])(?:байна|байгаа|байсан|байх|болно|болсон|юм|шүү|дээ|даа|дөө|дүү|гэж|гээд|гэдэг|тэгээд|яагаад|хэрхэн|яаж|юу|хэн|хаана|тухай|талаар|хооронд|дээр|доор|өмнө|дараа|хамт|учир|харин|гэхдээ|болон|эсвэл|бас|мөн|бүр|маш|их|бага|сайн|муу|шинэ|хуучин|одоо|бид|бидний|миний|таны|энэ|тэр|бүх|хүн|хүмүүс|залуус|амьдрал|ажил|мөнгө|цаг|өдөр|жил|улс|хот|сургууль|ном|дуу|хөгжим|кино|тоглоом|түүх|соёл|урлаг|бөх|хоол|машин|мэдээ|яриа|ярилцлага|дугаар|анги|бичлэг|суваг|үзэгч|зочин|хөтлөгч|монгол|монголын|улаанбаатар)(?=$|[^а-яөүёa-z])",
    re.IGNORECASE,
)
FOREIGN_CYRILLIC_RE = re.compile(
    r"[ӘәҒғҚқҢңҰұҺһІіЩщЪъ]|(?:^|[^а-яё])(?:что|как|это|для|при|без|про|или|если|когда|почему|зачем|кто|где|здесь|очень|только|можно|нужно|надо|будет|было|есть|нет|все|всё|ещё|уже|после|через|между|против|выпуск|серия|обзор|часть|сегодня|люди|мира|жизнь|время|деньги|россии|россия|москва|интервью|подкаст|канал|потому|который|которая|которые|свой|свои|наш|наши|ваш|ваши|также|даже)(?=$|[^а-яё])",
    re.IGNORECASE,
)
HTML_TAG_RE = re.compile(r"<[^>]+>")


def classify_mongolian_fast(df: pd.DataFrame) -> pd.Series:
    country = df["channel_country"].fillna("").astype(str) if "channel_country" in df.columns else pd.Series("", index=df.index)
    head_text = df["title"].fillna("") + " " + df["channel_title"].fillna("")

    blocked = country.isin(BLOCKED_COUNTRIES)
    mn_hits = head_text.str.count(MN_SIGNAL_RE).astype("int16")
    for_hits = head_text.str.count(FOREIGN_CYRILLIC_RE).astype("int16")

    vid_is_mn = (~blocked) & (
        ((country == "MN") & (for_hits <= mn_hits)) |
        ((mn_hits >= 1) & (mn_hits > for_hits))
    )

    ch_stats = pd.DataFrame({
        "cid": df["channel_id"],
        "is_mn": vid_is_mn.astype("int16"),
        "has_for": (for_hits >= 2).astype("int16"),
        "blocked": blocked.astype("int16"),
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

    return (~blocked) & (vid_is_mn | df["channel_id"].isin(mn_channels)) & (for_hits < 3)


def compute_market_normalized_score(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    norm_score = np.zeros(n, dtype=np.float32)

    for is_mn_flag in (False, True):
        mask = (df["is_mongolian"].to_numpy() == is_mn_flag)
        if not np.any(mask):
            continue

        sub = df.loc[mask]
        like_pct = sub["like_ratio"].rank(pct=True, method="average").to_numpy(dtype=np.float32)
        out_pct = np.minimum(sub["outlier_ratio"], 25.0).rank(pct=True, method="average").to_numpy(dtype=np.float32)
        view_pct = np.log1p(np.maximum(sub["views"], 0)).rank(pct=True, method="average").to_numpy(dtype=np.float32)
        base_gem_pct = sub["gem_score"].rank(pct=True, method="average").to_numpy(dtype=np.float32)

        cohort_score = (
            (like_pct * 34.0)
            + (out_pct * 30.0)
            + (view_pct * 18.0)
            + (base_gem_pct * 18.0)
        )
        norm_score[mask] = cohort_score

    return norm_score


REQUIRED_COLS = [
    "video_id",
    "title",
    "channel_id",
    "channel_title",
    "channel_avatar",
    "channel_subs",
    "channel_median_views",
    "channel_country",
    "thumbnail",
    "views",
    "like_ratio",
    "outlier_ratio",
    "gem_score",
    "duration_min",
    "release_year",
    "published_at",
    "pitch",
    "tags",
]


@st.cache_resource(max_entries=1)
def load_search_engine(file_mtime: float):
    if not os.path.exists(PARQUET_PATH):
        return pd.DataFrame(), None, None, pd.DataFrame()

    try:
        pf = pq.ParquetFile(PARQUET_PATH)
        available_cols = set(pf.schema_arrow.names)
        cols_to_read = [c for c in REQUIRED_COLS if c in available_cols]

        chunks = []
        for rg_idx in range(pf.num_row_groups):
            try:
                tbl = pf.read_row_group(rg_idx, columns=cols_to_read)
                chunks.append(tbl.to_pandas(self_destruct=True))
            except Exception:
                continue

        if not chunks:
            return pd.DataFrame(), None, None, pd.DataFrame()

        df = pd.concat(chunks, ignore_index=True)
        del chunks
        gc.collect()
    except Exception as e:
        st.error(f"Could not read `{PARQUET_PATH}`: {e}")
        return pd.DataFrame(), None, None, pd.DataFrame()

    defaults = {
        "channel_country": "",
        "channel_avatar": "",
        "thumbnail": "",
        "pitch": "",
        "tags": "",
        "published_at": "",
        "release_year": 2024,
        "channel_subs": 0,
        "channel_median_views": 1,
        "views": 0,
        "like_ratio": 0.0,
        "outlier_ratio": 1.0,
        "gem_score": 0.0,
        "duration_min": 10.0,
    }
    for col, default_val in defaults.items():
        if col not in df.columns:
            df[col] = default_val
        elif isinstance(default_val, str):
            df[col] = df[col].fillna("").astype(str)
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)

    df["pitch"] = df["pitch"].str.slice(0, 180)
    df["tags"] = df["tags"].str.slice(0, 180)
    df["like_ratio"] = df["like_ratio"].astype(np.float32)
    df["outlier_ratio"] = df["outlier_ratio"].astype(np.float32)
    df["gem_score"] = df["gem_score"].astype(np.float32)
    df["duration_min"] = df["duration_min"].astype(np.float32)

    df["is_mongolian"] = classify_mongolian_fast(df)
    df["market_score"] = compute_market_normalized_score(df)

    order_idx = np.argsort(-df["market_score"].to_numpy(dtype=np.float32))
    df = df.iloc[order_idx].reset_index(drop=True)

    clean_base = df[
        (~df["channel_country"].isin(BLOCKED_COUNTRIES))
        & (df["views"] >= 2_500)
    ]
    blended_pool = clean_base.head(4500).copy()

    corpus = (
        df["title"].fillna("") + " " +
        df["channel_title"].fillna("") + " " +
        df["tags"].fillna("")
    )
    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=5000,
        ngram_range=(1, 1),
        min_df=3,
        dtype=np.float32,
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    del corpus
    gc.collect()
    return df, vectorizer, tfidf_matrix, blended_pool


def filter_by_topic(target_df: pd.DataFrame, channel_name: str) -> pd.DataFrame:
    if channel_name == "All" or target_df.empty:
        return target_df
    pat = COMPILED_CHANNEL_PATTERNS.get(channel_name)
    if pat is None:
        return target_df

    title_match = target_df["title"].str.contains(pat, na=False)
    channel_match = target_df["channel_title"].str.contains(pat, na=False)
    meta_text = target_df["tags"].fillna("") + " " + target_df["pitch"].fillna("")
    meta_strong_match = meta_text.str.count(pat) >= 3

    matched = title_match | channel_match | meta_strong_match

    excl_pat = CATEGORY_EXCLUSIONS.get(channel_name)
    if excl_pat is not None:
        head_text = target_df["title"].fillna("") + " " + target_df["channel_title"].fillna("")
        is_noise = head_text.str.contains(excl_pat, na=False)
        matched = matched & (~is_noise)

    return target_df[matched]


@st.cache_data(max_entries=24, show_spinner=False)
def get_curated_rotation(
    _full_df: pd.DataFrame,
    _blended_pool: pd.DataFrame,
    seed: int,
    channel_filter: str = "All",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    if channel_filter == "All":
        pool = _blended_pool
    else:
        topic_df = filter_by_topic(_full_df, channel_filter)
        clean_topic = topic_df[
            (~topic_df["channel_country"].isin(BLOCKED_COUNTRIES))
            & (topic_df["views"] >= 1_500)
        ]
        pool = clean_topic.head(2500) if not clean_topic.empty else topic_df.head(2500)

    if pool.empty:
        return pd.DataFrame(), pd.DataFrame()

    picks = []
    used_cids = set()
    used_vids = set()

    def sample_slot(candidates: pd.DataFrame):
        cand = candidates[~candidates["channel_id"].isin(used_cids)]
        if cand.empty:
            return
        top_cand = cand.head(160)
        weights = np.maximum(top_cand["market_score"].to_numpy(dtype=np.float64), 1.0) ** 2.2
        weights = weights / weights.sum()
        chosen_pos = int(rng.choice(len(top_cand), p=weights))
        chosen = top_cand.iloc[chosen_pos]
        picks.append(chosen)
        used_cids.add(chosen["channel_id"])
        used_vids.add(chosen["video_id"])

    podcast_pat = COMPILED_CHANNEL_PATTERNS["Podcasts & Talks"]
    pod_cand = pool[
        (pool["duration_min"] >= 25)
        & (pool["duration_min"] <= 160)
        & (pool["title"].str.contains(podcast_pat, na=False) | pool["channel_title"].str.contains(podcast_pat, na=False))
    ]
    sample_slot(pod_cand if not pod_cand.empty else pool)

    essay_cand = pool[
        (pool["duration_min"] >= 10)
        & (pool["duration_min"] <= 65)
        & (pool["outlier_ratio"] >= 1.5)
    ]
    sample_slot(essay_cand if not essay_cand.empty else pool)

    sample_slot(pool)

    if len(picks) < 3:
        for _ in range(3 - len(picks)):
            sample_slot(pool)

    hero_df = pd.DataFrame(picks) if picks else pool.head(3)

    rest = pool[~pool["video_id"].isin(used_vids)].drop_duplicates(subset=["channel_id"], keep="first").head(750).copy()
    if not rest.empty:
        rest["_roll"] = rest["market_score"].to_numpy(dtype=np.float64) * rng.uniform(0.68, 1.32, size=len(rest))
        rest = rest.sort_values("_roll", ascending=False).drop(columns=["_roll"])

    return hero_df, rest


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


def make_safe_pitch(row: pd.Series) -> str:
    raw = str(row.get("pitch") or "")
    cleaned = " ".join(HTML_TAG_RE.sub(" ", raw).split())
    if len(cleaned) >= 12:
        return html.escape(cleaned[:160])

    tags_raw = str(row.get("tags") or "").strip()
    tags_clean = " ".join(HTML_TAG_RE.sub(" ", tags_raw).split())
    if tags_clean:
        return html.escape(f"Topics: {tags_clean[:140]}")

    dur_mins = int(round(float(row.get("duration_min") or 0)))
    subs = format_views(int(row.get("channel_subs") or 0))
    ch = str(row.get("channel_title") or "Independent Creator")
    return html.escape(f"{dur_mins}-minute feature broadcast by {ch} ({subs} subscribers).")


def render_episode_card(row: pd.Series, show_year: bool = False):
    avatar_url = html.escape(str(row["channel_avatar"] or "https://www.gravatar.com/avatar/?d=mp"))
    thumb_url = html.escape(str(row["thumbnail"] or ""))
    ch_name = html.escape(" ".join(str(row["channel_title"] or "Unknown").split()))
    ep_title = html.escape(" ".join(str(row["title"] or "Untitled").split()))
    ep_pitch = make_safe_pitch(row)

    outlier_badge = (
        f'<span class="ep-badge-outlier">{row["outlier_ratio"]:.1f}x breakout</span>'
        if row["outlier_ratio"] >= 2.0
        else ""
    )
    mn_badge = '<span class="ep-badge-mn">MN</span>' if row.get("is_mongolian", False) else ""
    year_suffix = f" · {int(row['release_year'])}" if show_year else ""

    card_html = (
        f'<div class="ep-card">'
        f'<div class="ep-thumb-wrap">'
        f'<img src="{thumb_url}" loading="lazy" />'
        f'{outlier_badge}{mn_badge}'
        f'<span class="ep-duration">{format_duration(row["duration_min"])}</span>'
        f'</div>'
        f'<div class="ep-body">'
        f'<div class="ep-channel-row">'
        f'<img class="ep-avatar" src="{avatar_url}" />'
        f'<span class="ep-channel-name">{ch_name}</span>'
        f'</div>'
        f'<div class="ep-title">{ep_title}</div>'
        f'<div class="ep-pitch">{ep_pitch}</div>'
        f'<div class="ep-stats">'
        f'<span>{format_views(int(row["views"]))} views{year_suffix}</span>'
        f'<span class="stat-approval">{row["like_ratio"]:.1f}% approval</span>'
        f'</div>'
        f'</div>'
        f'</div>'
    )
    st.markdown(card_html, unsafe_allow_html=True)


def clear_watch_qp():
    if "v" in st.query_params:
        del st.query_params["v"]
    st.session_state.active_video_id = None


def open_screening_room(video_id: str):
    st.session_state.active_video_id = video_id
    st.query_params["v"] = video_id


def mark_welcome_seen():
    st.session_state.welcome_shown = True
    st.query_params["onboarded"] = "1"


@st.dialog("Welcome to Dead Air", width="large", on_dismiss=mark_welcome_seen)
def render_welcome_dialog(total_episodes: int, total_channels: int):
    # Mark seen immediately so closing via X or backdrop never re-triggers it on subsequent reruns
    mark_welcome_seen()

    st.markdown(
        f"""
        <div style="font-family: 'Newsreader', Georgia, serif; font-size: 1.35rem; color: #f4f1ea; line-height: 1.45; margin-bottom: 1rem;">
            YouTube's home feed optimizes for clickbait and algorithmic momentum. <strong>Dead Air</strong> is an independent broadcast archive indexing <strong>{total_episodes:,} long-form episodes</strong> across <strong>{total_channels:,} creators</strong> worldwide.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="guide-box">
                <div class="guide-step-num">01 · Unified Discovery Stream</div>
                <div class="guide-step-title">Global & Local Blended Together</div>
                <div class="guide-step-desc">Scores are calibrated by audience market size so international essays and local creators appear side by side in one unified rotation.</div>
            </div>
            <div class="guide-box">
                <div class="guide-step-num">02 · Topic Channels</div>
                <div class="guide-step-title">Title-Verified Bilingual Filtering</div>
                <div class="guide-step-desc">Switch topic pills (Science & Math, History & Culture, Society & Design, Tech & AI, Cinema & Music, Space & Cosmos, Podcasts) to filter cleanly across the full archive.</div>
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
                <div class="guide-step-desc">Click <strong>Watch</strong> on any card to open the distraction-free player alongside TF-IDF cosine-similar recommendations.</div>
            </div>
            <div class="guide-box">
                <div class="guide-step-num">04 · Vault Analytics</div>
                <div class="guide-step-title">Interactive Data Insights</div>
                <div class="guide-step-desc">Click <strong>Analytics</strong> in the toolbar to inspect interactive Plotly charts of outlier multipliers, runtime approval, and top creators.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b1, b2 = st.columns([2, 1])
    with b1:
        if st.button("Start Exploring Archive", type="primary", use_container_width=True, key="welcome_go"):
            st.rerun()
    with b2:
        if st.button("Surprise Tape", use_container_width=True, key="welcome_rand"):
            if not df.empty:
                pick = df.head(400).sample(1).iloc[0]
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

    mn_tag = " · MN" if row.get("is_mongolian", False) else ""
    st.markdown(
        f"""
        <div style="margin-top:1rem;">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.74rem;color:#e68a45;text-transform:uppercase;letter-spacing:0.06em;">
                {html.escape(str(row['channel_title']))} · {int(row['channel_subs']):,} subscribers{mn_tag}
            </div>
            <h2 style="font-family:'Newsreader',Georgia,serif;font-weight:500;font-size:1.65rem;margin:0.25rem 0 0.5rem 0;color:#f4f1ea;">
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
                <div class="signal-val" style="color:#e68a45;">{row['outlier_ratio']:.1f}x channel avg</div>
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
            "<div style='font-family:\"Newsreader\",serif;font-size:1.2rem;margin:1.25rem 0 0.65rem 0;color:#f4f1ea;'>More Like This</div>",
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
                    <div style="background:#13151a;border:1px solid rgba(255,248,238,0.08);border-radius:10px;padding:0.65rem;">
                        <img src="{html.escape(str(rel['thumbnail']))}" style="width:100%;aspect-ratio:16/9;object-fit:cover;border-radius:6px;margin-bottom:0.45rem;" />
                        <div style="font-size:0.72rem;color:#a6abb6;font-weight:600;">{html.escape(str(rel['channel_title']))}</div>
                        <div style="font-family:'Newsreader',serif;font-size:0.95rem;color:#f4f1ea;line-height:1.3;margin:0.2rem 0 0.4rem 0;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;">
                            {html.escape(str(rel['title']))}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button("Play Tape", key=f"rel_play_{video_id}_{rel['video_id']}", use_container_width=True):
                    open_screening_room(rel["video_id"])
                    st.rerun()


def render_analytics_view(view_df: pd.DataFrame, full_df: pd.DataFrame):
    head_left, head_right = st.columns([4.5, 1])
    with head_left:
        st.markdown(
            """
            <div class="section-header" style="margin-top:0.25rem;margin-bottom:0.5rem;">
                <div class="section-title">Vault Analytics & Algorithmic Telemetry</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with head_right:
        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        if st.button("← Back to Archive", use_container_width=True, key="btn_close_analytics"):
            st.session_state.show_analytics = False
            st.rerun()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Episodes", f"{len(view_df):,}", f"of {len(full_df):,} total")
    m2.metric("Median Outlier Ratio", f"{view_df['outlier_ratio'].median():.2f}x", f"Max {view_df['outlier_ratio'].max():.1f}x")
    m3.metric("Avg Bayesian Approval", f"{view_df['like_ratio'].mean():.2f}%", "Prior-smoothed")
    m4.metric("Median Runtime", f"{view_df['duration_min'].median():.0f} min", f"{full_df['channel_id'].nunique():,} creators")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    sample_df = view_df.head(600).copy()
    sample_df["Segment"] = np.where(sample_df["is_mongolian"], "Local (MN)", "International")

    c_left, c_right = st.columns(2, gap="large")
    with c_left:
        fig_scatter = px.scatter(
            sample_df,
            x="channel_median_views",
            y="views",
            color="Segment",
            size="market_score",
            hover_name="title",
            hover_data={"channel_title": True, "outlier_ratio": ":.1f", "like_ratio": ":.1f", "market_score": ":.1f"},
            log_x=True,
            log_y=True,
            color_discrete_map={"Local (MN)": "#60a5fa", "International": "#e68a45"},
            title="Outlier Breakout Detection (Views vs. Baseline)",
            labels={"channel_median_views": "Channel Median Views (log)", "views": "Episode Views (log)"},
        )
        fig_scatter.update_layout(
            paper_bgcolor="#13151a",
            plot_bgcolor="#0b0c0e",
            font=dict(color="#f4f1ea", size=12),
            title=dict(font=dict(size=15), x=0.02, y=0.96),
            margin=dict(l=70, r=24, t=75, b=60),
            height=410,
            xaxis=dict(automargin=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(automargin=True, gridcolor="rgba(255,255,255,0.06)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        )
        st.plotly_chart(fig_scatter, use_container_width=True, theme=None)

    with c_right:
        capped_dur = sample_df[sample_df["duration_min"] <= 240]
        fig_hist = px.histogram(
            capped_dur,
            x="duration_min",
            y="like_ratio",
            histfunc="avg",
            color="Segment",
            barmode="group",
            nbins=16,
            color_discrete_map={"Local (MN)": "#60a5fa", "International": "#34d399"},
            title="Average Bayesian Approval (%) by Runtime",
            labels={"duration_min": "Duration (Minutes)", "like_ratio": "Avg Approval (%)"},
        )
        fig_hist.update_layout(
            paper_bgcolor="#13151a",
            plot_bgcolor="#0b0c0e",
            font=dict(color="#f4f1ea", size=12),
            title=dict(font=dict(size=15), x=0.02, y=0.96),
            margin=dict(l=70, r=24, t=75, b=60),
            height=410,
            xaxis=dict(automargin=True, gridcolor="rgba(255,255,255,0.06)"),
            yaxis=dict(automargin=True, title_text="Avg Approval (%)", gridcolor="rgba(255,255,255,0.06)"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
        )
        st.plotly_chart(fig_hist, use_container_width=True, theme=None)

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    top_creators = (
        view_df.groupby(["channel_title"], as_index=False)
        .agg(
            episodes=("video_id", "count"),
            avg_score=("market_score", "mean"),
            max_outlier=("outlier_ratio", "max"),
        )
        .sort_values("avg_score", ascending=False)
        .head(12)
    )
    top_creators["Label"] = top_creators["channel_title"].astype(str).str.slice(0, 28)
    fig_bar = px.bar(
        top_creators.iloc[::-1],
        x="avg_score",
        y="Label",
        orientation="h",
        color="max_outlier",
        color_continuous_scale="YlOrRd",
        hover_data={"episodes": True, "max_outlier": ":.1f", "avg_score": ":.1f"},
        title="Top 12 Independent Creators in Current View (Market-Normalized Score)",
        labels={"avg_score": "Normalized Quality Score", "Label": "", "max_outlier": "Peak Outlier (x)"},
    )
    fig_bar.update_layout(
        paper_bgcolor="#13151a",
        plot_bgcolor="#0b0c0e",
        font=dict(color="#f4f1ea", size=12),
        title=dict(font=dict(size=15), x=0.02, y=0.96),
        margin=dict(l=185, r=30, t=65, b=55),
        height=440,
        xaxis=dict(automargin=True, gridcolor="rgba(255,255,255,0.06)"),
        yaxis=dict(automargin=True),
    )
    st.plotly_chart(fig_bar, use_container_width=True, theme=None)


parquet_mtime = os.path.getmtime(PARQUET_PATH) if os.path.exists(PARQUET_PATH) else 0.0
df, vectorizer, tfidf_matrix, blended_pool = load_search_engine(parquet_mtime)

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
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

qp_query = st.query_params.get("q", "")
qp_ch_key = st.query_params.get("ch", "All")
default_channel = QP_KEY_TO_CHANNEL.get(qp_ch_key, "All")

ctrl_search, ctrl_filters, ctrl_analytics, ctrl_random, ctrl_queue, ctrl_help = st.columns([4.8, 1.05, 1.2, 1.15, 1.1, 0.85])

with ctrl_search:
    search_query = st.text_input(
        "Search the archive",
        value=qp_query,
        placeholder="Search essays, forgotten history, architecture, cinema, podcasts...",
        label_visibility="collapsed",
        key="main_search_input",
    )

with ctrl_filters:
    with st.popover("Filters", use_container_width=True):
        sort_by = st.selectbox(
            "Sort episodes by",
            ["Curated Mix", "Normalized Quality", "Raw Gem Score", "Breakout Multiplier", "Highest Approval", "Newest First", "Longest Runtime"],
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
    analytics_label = "Analytics ✓" if st.session_state.show_analytics else "Analytics"
    if st.button(analytics_label, use_container_width=True, key="btn_analytics_toggle"):
        st.session_state.show_analytics = not st.session_state.show_analytics
        st.rerun()

with ctrl_random:
    if st.button("Random Tape", use_container_width=True, key="btn_random_tape"):
        active_ch = selected_channel if "selected_channel" in locals() else default_channel
        pool = filter_by_topic(df, active_ch) if active_ch != "All" else blended_pool
        if pool.empty:
            pool = df
        pick = pool.head(400).sample(1).iloc[0]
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
        st.session_state.welcome_shown = False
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
    selected_channel = "All"

if search_query != qp_query:
    if search_query.strip():
        st.query_params["q"] = search_query.strip()
    elif "q" in st.query_params:
        del st.query_params["q"]

desired_ch_key = CHANNEL_TO_QP_KEY.get(selected_channel, "All")
if desired_ch_key != qp_ch_key:
    if desired_ch_key == "All":
        if "ch" in st.query_params:
            del st.query_params["ch"]
    else:
        st.query_params["ch"] = desired_ch_key

if st.session_state.show_analytics:
    filtered_for_stats = filter_by_topic(df, selected_channel)
    if filtered_for_stats.empty:
        st.info("No episodes match the current filters to visualize.")
    else:
        render_analytics_view(filtered_for_stats, df)
    st.stop()

is_curated_rotation_mode = (
    not search_query.strip()
    and duration_band == "All Lengths"
    and channel_size == "All Creators"
    and not outlier_only
    and sort_by == "Curated Mix"
)


@st.fragment
def render_live_broadcast_and_grid(base_df: pd.DataFrame, use_curated_rotation: bool, active_topic: str):
    if use_curated_rotation:
        sh_left, sh_right = st.columns([4.8, 1])
        with sh_left:
            title_suffix = f" · {active_topic}" if active_topic != "All" else " · Handpicked For This Session"
            st.markdown(
                f"""
                <div class="section-header" style="margin-bottom:0.4rem;">
                    <div class="section-title">Curated Rotation{html.escape(title_suffix)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sh_right:
            st.markdown("<div style='height:1.35rem;'></div>", unsafe_allow_html=True)
            if st.button("↻ Shuffle Picks", use_container_width=True, key="btn_shuffle_featured"):
                st.session_state.curation_seed = random.randint(1, 9_999_999)
                st.session_state.page_limit = 18
                st.rerun(scope="fragment")

        picks, archive_df = get_curated_rotation(df, blended_pool, st.session_state.curation_seed, active_topic)
        slot_labels = ["PODCAST & CONVERSATION", "BREAKOUT ESSAY", "EDITOR'S WILDCARD"]
        b_cols = st.columns(3)
        for idx, (_, row) in enumerate(picks.iterrows()):
            with b_cols[idx]:
                tag = slot_labels[idx] if idx < len(slot_labels) else "FEATURED"
                st.markdown(
                    f"<div style='font-family:\"JetBrains Mono\",monospace;font-size:0.66rem;color:#e68a45;letter-spacing:0.08em;margin-bottom:0.35rem;'>{tag}</div>",
                    unsafe_allow_html=True,
                )
                render_episode_card(row, show_year=False)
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
                        st.rerun(scope="fragment")
    else:
        archive_df = base_df

    if search_query.strip():
        header_label = f"Results for “{html.escape(search_query.strip())}”"
    elif active_topic != "All":
        header_label = f"{active_topic} · Discovery Feed"
    else:
        header_label = "The Archive · Unified Discovery Feed"

    sub_count = f"{total_episodes:,} total indexed" if (use_curated_rotation and active_topic == "All") else f"{len(archive_df):,} episodes matching"
    st.markdown(
        f"""
        <div class="section-header">
            <div class="section-title">{header_label}</div>
            <div class="section-sub">{sub_count}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if archive_df.empty:
        st.info("No episodes matched those exact filters. Try broadening your runtime or clearing the search box.")
        return

    visible_df = archive_df.head(st.session_state.page_limit)
    rows_list = list(visible_df.iterrows())

    for row_start in range(0, len(rows_list), 3):
        cols = st.columns(3)
        for col_idx in range(3):
            if row_start + col_idx >= len(rows_list):
                break
            _, row = rows_list[row_start + col_idx]
            with cols[col_idx]:
                render_episode_card(row, show_year=True)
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
                        st.rerun(scope="fragment")

    if len(archive_df) > st.session_state.page_limit:
        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        _, mid_col, _ = st.columns([1.5, 1, 1.5])
        with mid_col:
            remaining = len(archive_df) - st.session_state.page_limit
            if st.button(f"Load More ({min(18, remaining)} of {remaining:,} remaining)", use_container_width=True, key="btn_load_more"):
                st.session_state.page_limit += 18
                st.rerun(scope="fragment")


if is_curated_rotation_mode:
    render_live_broadcast_and_grid(df, use_curated_rotation=True, active_topic=selected_channel)
else:
    filtered = filter_by_topic(df, selected_channel)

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
        filtered["_rank"] = (filtered["_sim"] * 100) + (filtered["market_score"] * 0.25)
        filtered = filtered.sort_values("_rank", ascending=False)
    else:
        if sort_by in ("Curated Mix", "Normalized Quality"):
            filtered = filtered.sort_values("market_score", ascending=False)
        elif sort_by == "Raw Gem Score":
            filtered = filtered.sort_values("gem_score", ascending=False)
        elif sort_by == "Breakout Multiplier":
            filtered = filtered.sort_values("outlier_ratio", ascending=False)
        elif sort_by == "Highest Approval":
            filtered = filtered.sort_values("like_ratio", ascending=False)
        elif sort_by == "Newest First":
            filtered = filtered.sort_values("published_at", ascending=False)
        elif sort_by == "Longest Runtime":
            filtered = filtered.sort_values("duration_min", ascending=False)

    render_live_broadcast_and_grid(filtered, use_curated_rotation=False, active_topic=selected_channel)

# Only open Welcome Guide once on first visit (never when opening a video link or after any interaction)
if st.session_state.active_video_id:
    render_screening_room(st.session_state.active_video_id, df, tfidf_matrix)
elif not st.session_state.welcome_shown and st.query_params.get("onboarded") != "1":
    render_welcome_dialog(total_episodes, total_channels)
