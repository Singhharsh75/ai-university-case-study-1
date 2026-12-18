"""Light and dark themes. Streamlit cannot switch its native theme from inside a running app, so the in-app switch uses CSS
variables applied to stable `data-testid` / `data-baseweb` hooks (never the generated emotion class names). The browser's own
Settings menu still works and is the fallback if a future Streamlit version renames a hook. Palette contrast is above 4.5:1."""

from __future__ import annotations

import streamlit as st

PALETTES = {
    "light": {"bg": "#f6f7fb", "surface": "#ffffff", "surface2": "#eef0f7", "text": "#1b2030", "muted": "#566074", "border": "#d9dde8",
              "primary": "#4338ca", "primary_text": "#ffffff", "shadow": "0 1px 3px rgba(20,25,50,.08), 0 4px 14px rgba(20,25,50,.06)",
              "ok": "#166534", "warn": "#92400e", "bad": "#b91c1c"},
    "dark": {"bg": "#0e1220", "surface": "#171c2e", "surface2": "#20263b", "text": "#e9ecf5", "muted": "#a6b0c6", "border": "#323a55",
             "primary": "#8f9bff", "primary_text": "#0e1220", "shadow": "0 1px 3px rgba(0,0,0,.45), 0 4px 14px rgba(0,0,0,.35)",
             "ok": "#6ee7a0", "warn": "#fcd34d", "bad": "#fca5a5"},
}


def css(name: str) -> str:
    p = PALETTES.get(name, PALETTES["light"])
    v = ";".join(f"--kai-{k.replace('_', '-')}:{val}" for k, val in p.items())
    return f"""
:root{{{v};--kai-radius:14px}}
[data-testid="stApp"]{{background:var(--kai-bg);color:var(--kai-text);color-scheme:{name}}}
[data-testid="stHeader"]{{background:transparent}}
[data-testid="stSidebar"]{{background:var(--kai-surface);border-right:1px solid var(--kai-border)}}
[data-testid="stApp"] h1,[data-testid="stApp"] h2,[data-testid="stApp"] h3,[data-testid="stApp"] h4,
[data-testid="stApp"] p,[data-testid="stApp"] li,[data-testid="stApp"] label,[data-testid="stApp"] span{{color:inherit}}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] *{{color:var(--kai-muted)!important}}
[data-testid="stApp"] h1{{font-weight:700;letter-spacing:-.02em}}
[data-testid="stVerticalBlockBorderWrapper"]{{border-radius:var(--kai-radius)}}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .kai-card-marker){{background:var(--kai-surface);box-shadow:var(--kai-shadow);border-color:var(--kai-border);transition:transform .15s ease,box-shadow .15s ease}}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .kai-card-marker):hover{{transform:translateY(-2px)}}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .kai-selected){{border:2px solid var(--kai-primary)}}
[data-testid="stChatMessage"]{{background:var(--kai-surface);border:1px solid var(--kai-border);border-radius:var(--kai-radius);box-shadow:var(--kai-shadow);animation:kai-in .18s ease-out}}
[data-testid="stChatInput"]{{border-radius:var(--kai-radius)}}
[data-testid="stChatInput"] textarea,[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-testid="stNumberInput"] input{{background:var(--kai-surface);color:var(--kai-text)}}
[data-baseweb="select"] > div,[data-baseweb="input"] > div{{background:var(--kai-surface)!important;border-color:var(--kai-border)!important;border-radius:10px}}
[data-baseweb="popover"] [role="listbox"],[data-baseweb="menu"]{{background:var(--kai-surface)!important;color:var(--kai-text)!important}}
[data-testid="stFileUploaderDropzone"]{{background:var(--kai-surface);border:2px dashed var(--kai-border);border-radius:var(--kai-radius)}}
[data-testid="stFileUploaderDropzone"] *{{color:var(--kai-text)!important}}
[data-testid="stMetric"]{{background:var(--kai-surface);border:1px solid var(--kai-border);border-radius:var(--kai-radius);padding:.7rem .9rem;box-shadow:var(--kai-shadow)}}
[data-testid="stMetricLabel"] *{{color:var(--kai-muted)!important}}
[data-testid="stExpander"]{{background:var(--kai-surface);border:1px solid var(--kai-border);border-radius:12px}}
[data-testid="stExpander"] summary:hover{{background:var(--kai-surface2)}}
.stButton > button,[data-testid="stFormSubmitButton"] > button,[data-testid="stDownloadButton"] > button{{border-radius:10px;border:1px solid var(--kai-border);background:var(--kai-surface);color:var(--kai-text);transition:background .12s ease,transform .12s ease}}
.stButton > button:hover,[data-testid="stFormSubmitButton"] > button:hover{{background:var(--kai-surface2);border-color:var(--kai-primary);transform:translateY(-1px)}}
.stButton > button[kind="primary"],[data-testid="stFormSubmitButton"] > button[kind="primaryFormSubmit"]{{background:var(--kai-primary);color:var(--kai-primary-text);border-color:var(--kai-primary)}}
.stButton > button:focus-visible{{outline:3px solid var(--kai-primary);outline-offset:2px}}
.kai-hero{{padding:1.2rem 0 .4rem}}
.kai-hero h1{{font-size:2.2rem;margin:0}}
.kai-sub{{color:var(--kai-muted);font-size:1.05rem;margin:.2rem 0 1rem}}
.kai-badge{{display:inline-block;padding:.12rem .6rem;border-radius:999px;font-size:.78rem;font-weight:600;border:1px solid var(--kai-border);background:var(--kai-surface2)}}
.kai-ok{{color:var(--kai-ok)}} .kai-warn{{color:var(--kai-warn)}} .kai-bad{{color:var(--kai-bad)}}
.kai-brand{{font-size:1.25rem;font-weight:700;letter-spacing:-.01em}}
.kai-excerpt{{border-left:3px solid var(--kai-primary);padding:.1rem .8rem;color:var(--kai-text);background:var(--kai-surface2);border-radius:0 8px 8px 0;white-space:pre-wrap}}
@keyframes kai-in{{from{{opacity:0;transform:translateY(4px)}}to{{opacity:1;transform:none}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important;transition:none!important}}}}
"""


def apply(name: str) -> None:
    st.markdown(f"<style>{css(name)}</style>", unsafe_allow_html=True)
