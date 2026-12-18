"""Page-wide CSS and the header banner ("stadium at night" look)."""
import html

import streamlit as st

NEON = "#22c55e"
AMBER = "#f59e0b"
SLATE = "#94a3b8"

CSS = f"""
<style>
.block-container {{padding-top: 3.5rem;}}
/* metric cards */
div[data-testid="stMetric"] {{
    background: linear-gradient(160deg, #13203d 0%, #0d1528 100%);
    border: 1px solid #22c55e40; border-top: 3px solid #22c55e; border-radius: 14px; padding: 10px 12px;
}}
div[data-testid="stMetricValue"] {{font-weight: 700; font-size: 1.7rem;}}
section[data-testid="stSidebar"] div[data-testid="stMetricValue"] {{font-size: 1.35rem;}}
/* hero banner */
.kp-hero {{
    /* stadium at night: floodlight glow over mown grass stripes */
    border-radius: 18px; padding: 30px 32px; margin-bottom: 18px;
    background:
      radial-gradient(ellipse at 15% -20%, rgba(255,255,255,.22) 0%, rgba(255,255,255,0) 45%),
      radial-gradient(ellipse at 85% -20%, rgba(255,255,255,.16) 0%, rgba(255,255,255,0) 45%),
      repeating-linear-gradient(90deg, #14532d 0 70px, #166534 70px 140px);
    border: 1px solid #22c55e55;
    box-shadow: inset 0 -60px 80px rgba(11,17,32,.85);
}}
.kp-hero h1 {{text-shadow: 0 2px 12px rgba(0,0,0,.6);}}
.kp-hero h1 {{margin: 0; font-size: 2.4rem; letter-spacing: .5px;}}
.kp-hero p {{margin: 6px 0 0; color: #cbd5e1; font-size: 1.05rem;}}
.kp-live {{display: inline-block; background: #f1f5f9; color: #0b1120; font-weight: 800;
          font-size: .75rem; padding: 2px 10px; border-radius: 999px; margin-right: 8px;}}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, badge: str):
    st.markdown(
        f'<div class="kp-hero"><span class="kp-live">{html.escape(badge)}</span>'
        f'<h1>⚽ {html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
        unsafe_allow_html=True)

