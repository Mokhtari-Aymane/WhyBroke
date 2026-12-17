"""Shared visual tokens and Plotly styling for the WhyBroke field report."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

PAPER = "#F4F1EA"
INK = "#1B1B1A"
MUTED = "#55514A"
RULE = "#D9D3C7"
SIGNAL = "#D6402B"
SIGNAL_TEXT = "#B12F20"
SLATE = "#2F5D7C"

DISPLAY_FONT = 'Georgia, "Source Serif 4", "Times New Roman", serif'
BODY_FONT = '"IBM Plex Sans", "Segoe UI", Arial, sans-serif'
MONO_FONT = '"IBM Plex Mono", Consolas, "Courier New", monospace'

SPACING = {
    "xs": "4px",
    "sm": "8px",
    "md": "12px",
    "base": "16px",
    "lg": "24px",
    "xl": "40px",
    "xxl": "64px",
}

TYPE_SCALE = {
    "small": "14px",
    "body": "16px",
    "large": "20px",
    "title": "clamp(2rem, 3.2vw, 3.25rem)",
    "display": "clamp(2.5rem, 5vw, 4.5rem)",
}

BLAME_SCALE = (
    (0.0, "#F3D8D1"),
    (0.45, "#E88A77"),
    (1.0, SIGNAL),
)

pio.templates["whybroke_field_report"] = go.layout.Template(
    layout=go.Layout(
        font=dict(family=BODY_FONT, size=14, color=INK),
        title=dict(font=dict(family=DISPLAY_FONT, size=22, color=INK), x=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[INK],
        margin=dict(l=48, r=24, t=54, b=44),
        hoverlabel=dict(
            bgcolor=PAPER,
            bordercolor=RULE,
            font=dict(family=MONO_FONT, size=14, color=INK),
        ),
        xaxis=dict(
            gridcolor=RULE,
            linecolor=RULE,
            zerolinecolor=RULE,
            tickfont=dict(family=MONO_FONT, size=14, color=MUTED),
            title_font=dict(family=BODY_FONT, size=14, color=MUTED),
        ),
        yaxis=dict(
            gridcolor=RULE,
            linecolor=RULE,
            zerolinecolor=RULE,
            tickfont=dict(family=MONO_FONT, size=14, color=MUTED),
            title_font=dict(family=BODY_FONT, size=14, color=MUTED),
        ),
    )
)
pio.templates.default = "whybroke_field_report"


def build_css() -> str:
    """Return the single global stylesheet injected by the Streamlit app."""
    return f"""
    <style>
    :root {{
      --paper: {PAPER};
      --ink: {INK};
      --muted: {MUTED};
      --rule: {RULE};
      --signal: {SIGNAL};
      --signal-text: {SIGNAL_TEXT};
      --slate: {SLATE};
      --display-font: {DISPLAY_FONT};
      --body-font: {BODY_FONT};
      --mono-font: {MONO_FONT};
    }}
    html, body {{
      font-family: var(--body-font);
      color: var(--ink);
      font-size: {TYPE_SCALE["body"]};
    }}
    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
      background: var(--paper);
      color: var(--ink);
    }}
    [data-testid="stAppViewContainer"] {{
      min-height: 100vh;
    }}
    [data-testid="stMainBlockContainer"] {{
      max-width: 1480px;
      padding-top: {SPACING["xl"]};
      padding-bottom: {SPACING["xxl"]};
      padding-left: clamp(24px, 5vw, 88px);
      padding-right: clamp(24px, 5vw, 88px);
    }}
    [data-testid="stSidebar"] {{
      background: #EEEAE1;
      border-right: 1px solid var(--rule);
    }}
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
      gap: {SPACING["sm"]};
    }}
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {{
      margin-top: {SPACING["lg"]};
      margin-bottom: {SPACING["base"]};
    }}
    [data-testid="stSidebar"] h1 {{
      font-family: var(--display-font);
      font-size: 30px;
      font-weight: 500;
      letter-spacing: -0.035em;
      padding-bottom: {SPACING["md"]};
      border-bottom: 1px solid var(--rule);
    }}
    [data-testid="stHeading"] h1, h1 {{
      font-family: var(--display-font) !important;
      font-size: {TYPE_SCALE["title"]} !important;
      font-weight: 500 !important;
      line-height: 1.05 !important;
      letter-spacing: -0.025em !important;
    }}
    [data-testid="stSidebar"] [data-testid="stHeading"] h1 {{
      font-size: 30px !important;
    }}
    [data-testid="stSidebar"] [role="radiogroup"] > label {{
      border-left: 2px solid transparent;
      border-radius: 0;
      padding: {SPACING["sm"]} {SPACING["md"]};
      margin: 0;
      min-height: 42px;
      display: flex;
      align-items: center;
      transition: background-color 100ms ease;
    }}
    [data-testid="stSidebar"] [role="radio"][aria-checked="true"] {{
      border-left-color: var(--ink);
      font-weight: 650;
    }}
    h1, h2, h3 {{
      color: var(--ink);
      font-family: var(--display-font);
      font-weight: 500;
      letter-spacing: -0.025em;
    }}
    h1 {{
      font-size: {TYPE_SCALE["title"]};
      line-height: 1.05;
      max-width: 22ch;
      margin: 0 0 {SPACING["md"]};
    }}
    h2 {{
      font-size: clamp(1.55rem, 2.2vw, 2rem);
      line-height: 1.15;
      margin-top: {SPACING["xl"]};
      padding-top: {SPACING["lg"]};
      border-top: 1px solid var(--rule);
    }}
    h3 {{
      font-size: 1.35rem;
      line-height: 1.2;
      margin-top: {SPACING["xl"]};
      padding-top: {SPACING["lg"]};
      border-top: 1px solid var(--rule);
    }}
    p, label, li, [data-testid="stCaptionContainer"] {{
      color: var(--ink);
      line-height: 1.55;
    }}
    [data-testid="stCaptionContainer"], .stMarkdown small {{
      color: var(--muted);
      font-size: {TYPE_SCALE["small"]};
    }}
    code, [data-testid="stDataFrame"], [data-testid="stTable"] {{
      font-family: var(--mono-font);
    }}
    code {{
      color: var(--ink);
      background: transparent;
    }}
    [data-testid="stDataFrame"] {{
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
    }}
    [data-testid="stMetric"] {{
      padding: {SPACING["md"]} 0;
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
      background: transparent;
    }}
    [data-testid="stMetricLabel"] {{
      color: var(--muted);
      font-size: {TYPE_SCALE["small"]};
    }}
    [data-testid="stMetricValue"] {{
      color: var(--ink);
      font-family: var(--display-font);
      font-size: clamp(1.8rem, 3vw, 3rem);
      font-variant-numeric: tabular-nums;
    }}
    [data-testid="stAlert"] {{
      border-radius: 2px;
      box-shadow: none;
      border: 0;
      background: transparent;
      color: var(--ink);
    }}
    [data-testid="stAlertContentInfo"] {{
      border-left: 1px solid var(--rule);
      padding-left: {SPACING["md"]};
    }}
    [data-testid="stAlertContentError"],
    [data-testid="stAlertContentWarning"] {{
      border-left: 3px solid var(--signal);
      padding-left: {SPACING["md"]};
    }}
    [data-testid="stAlertContentSuccess"] {{
      border-left: 3px solid var(--ink);
      padding-left: {SPACING["md"]};
    }}
    [data-testid="stAlertContentError"] p {{
      font-family: var(--display-font);
      font-size: 20px;
      line-height: 1.25;
    }}
    [data-testid="stAlert"] *,
    [data-testid="stAlert"] {{
      background-color: transparent !important;
      color: var(--ink) !important;
    }}
    [data-testid="stAlert"] svg {{
      display: none;
    }}
    [data-testid="stExpander"] {{
      border: 1px solid var(--rule);
      border-radius: 2px;
      box-shadow: none;
      background: transparent;
    }}
    [data-testid="stExpander"] [class*="material-symbols"],
    [data-testid="stExpander"] [class*="material-icons"] {{
      display: none !important;
    }}
    [data-testid="stTabs"] button {{
      border-radius: 0;
      font-size: {TYPE_SCALE["body"]};
    }}
    [data-testid="stButton"] button, [data-testid="stDownloadButton"] button,
    [data-testid="stFormSubmitButton"] button {{
      min-height: 42px;
      border: 1px solid var(--ink);
      border-radius: 2px;
      background: transparent;
      color: var(--ink);
      box-shadow: none;
      font-weight: 600;
      transition: background-color 100ms ease, color 100ms ease;
    }}
    [data-testid="stButton"] button:hover, [data-testid="stDownloadButton"] button:hover,
    [data-testid="stFormSubmitButton"] button:hover {{
      background: var(--ink);
      color: var(--paper);
      border-color: var(--ink);
    }}
    [data-testid="stButton"] button[kind="primary"],
    [data-testid="stFormSubmitButton"] button[kind="primary"] {{
      background: var(--ink);
      color: var(--paper);
      border-color: var(--ink);
    }}
    [data-testid="stButton"] button[kind="primary"]:hover,
    [data-testid="stFormSubmitButton"] button[kind="primary"]:hover {{
      background: var(--ink);
      color: var(--paper);
      border-color: var(--ink);
    }}
    [data-testid="stButton"] button[kind="primary"] *,
    [data-testid="stFormSubmitButton"] button[kind="primary"] * {{
      color: var(--paper) !important;
    }}
    [data-testid="stButton"] button:focus-visible,
    [data-testid="stDownloadButton"] button:focus-visible,
    [data-testid="stFormSubmitButton"] button:focus-visible,
    input:focus-visible, textarea:focus-visible, [role="combobox"]:focus-visible {{
      outline: 3px solid var(--ink);
      outline-offset: 2px;
    }}
    input, textarea, [role="combobox"], [data-baseweb="select"] > div {{
      border-radius: 2px !important;
    }}
    [data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
    [data-testid="stSlider"] label, [data-testid="stSelectbox"] label,
    [data-testid="stFileUploader"] label {{
      font-size: {TYPE_SCALE["body"]};
      color: var(--ink);
    }}
    [data-testid="stFileUploader"] section {{
      border: 1px dashed var(--rule);
      border-radius: 2px;
      background: transparent;
    }}
    [data-testid="stPlotlyChart"] {{
      border-top: 1px solid var(--rule);
      border-bottom: 1px solid var(--rule);
      padding: {SPACING["sm"]} 0;
    }}
    #MainMenu, footer {{
      visibility: hidden;
    }}
    @media (max-width: 900px) {{
      [data-testid="stMainBlockContainer"] {{
        padding-top: {SPACING["lg"]};
        padding-left: {SPACING["lg"]};
        padding-right: {SPACING["lg"]};
      }}
    }}
    @media (prefers-reduced-motion: reduce) {{
      *, *::before, *::after {{
        scroll-behavior: auto !important;
        transition-duration: 0.01ms !important;
      }}
    }}
    </style>
    """
