
import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from utils import load_bert_model, predict_social_dilemma

st.set_page_config(
    page_title="CultureLens",
    layout="wide"
)

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"

@st.cache_resource
def get_model():
    return load_bert_model()


model, tokenizer, label_mapping = get_model()


@st.cache_data
def get_background_data_uri():
    image_path = Path(__file__).with_name("background.jpg")
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{image_data}"


def get_profile_image_data_uri():
    image_path = Path(__file__).with_name("photo-profile.jpeg")
    image_data = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{image_data}"


@st.cache_data
def load_data_insights():
    raw_data = pd.read_csv(
        DATA_DIR / "pact_culture_personalization_demographic_instances.csv",
        low_memory=False,
    )
    labeled_data = raw_data.loc[raw_data["source_gold_label"].notna()].copy()

    split_frames = []
    split_counts = {}
    for split_name in ("train", "validation", "test"):
        split_data = pd.read_csv(
            DATA_DIR / "processed" / f"{split_name}.csv",
            usecols=["source_gold_label"],
        )
        split_counts[split_name.title()] = len(split_data)
        split_frames.append(split_data)

    model_data = pd.concat(split_frames, ignore_index=True)
    return labeled_data, model_data, split_counts


@st.cache_data
def load_model_overview():
    with open(ROOT_DIR / "models" / "bert_best" / "config.json", encoding="utf-8") as file:
        bert_config = json.load(file)
    with open(RESULTS_DIR / "evaluation_summary.json", encoding="utf-8") as file:
        evaluation = json.load(file)

    comparison = pd.read_csv(RESULTS_DIR / "model_comparison.csv")
    histories = {
        model_name.upper(): pd.read_csv(RESULTS_DIR / f"{model_name}_history.csv")
        for model_name in ("bert", "lstm", "gru")
    }
    return bert_config, evaluation, comparison, histories


def style_chart_axes(fig, axis):
    fig.patch.set_facecolor("#1c1921")
    axis.set_facecolor("#1c1921")
    axis.tick_params(colors="#d8cede", labelsize=9)
    axis.xaxis.label.set_color("#a99daf")
    axis.yaxis.label.set_color("#a99daf")
    axis.grid(axis="x", color="#51465a", alpha=0.45)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_color("#403748")


def make_bar_chart(series, horizontal=False):
    fig, axis = plt.subplots(figsize=(7, 3.2))
    style_chart_axes(fig, axis)
    if horizontal:
        axis.barh(series.index.astype(str), series.values, color="#b66bc9")
        axis.grid(axis="y", visible=False)
        axis.set_xlabel("Records")
    else:
        axis.bar(series.index.astype(str), series.values, color="#b66bc9")
        axis.grid(axis="x", visible=False)
        axis.grid(axis="y", color="#51465a", alpha=0.45)
        axis.tick_params(axis="x", rotation=0)
        axis.set_ylabel("Records")
    fig.tight_layout()
    return fig


def make_donut_chart(series):
    fig, axis = plt.subplots(figsize=(5.3, 3.3))
    fig.patch.set_facecolor("#1c1921")
    axis.set_facecolor("#1c1921")
    colors = ["#c77bdd", "#9b59b5", "#e5a2ef"]
    axis.pie(
        series.values,
        labels=[str(label).title() for label in series.index],
        colors=colors[:len(series)],
        startangle=90,
        counterclock=False,
        autopct="%1.1f%%",
        pctdistance=0.78,
        wedgeprops={"width": 0.36, "edgecolor": "#1c1921", "linewidth": 3},
        textprops={"color": "#e8dfee", "fontsize": 9},
    )
    axis.text(
        0,
        0,
        f"{int(series.sum()):,}\nrecords",
        ha="center",
        va="center",
        color="#f4eff7",
        fontsize=11,
        fontweight="bold",
    )
    axis.axis("equal")
    fig.tight_layout()
    return fig


def render_chart(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def render_metric_cards(items, featured_index=None):
    columns = st.columns(len(items), gap="medium")
    featured_indices = (
        set(featured_index)
        if isinstance(featured_index, (list, tuple, set))
        else {featured_index}
    )
    for index, (column, (label, value, caption)) in enumerate(zip(columns, items)):
        card_class = "metric-card featured" if index in featured_indices else "metric-card"
        with column:
            st.markdown(
                f"""
                <div class="{card_class}">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                    <div class="metric-caption">{caption}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_section_heading(title, caption):
    st.markdown(
        f"""
        <div class="section-heading">
            <div class="panel-title">{title}</div>
            <div class="panel-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title, subtitle):
    profile_image = get_profile_image_data_uri()
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <div class="page-kicker">CULTURELENS · CULTURAL INTELLIGENCE</div>
                <div class="page-title">{title}</div>
                <div class="page-subtitle">{subtitle}</div>
            </div>
            <div class="header-actions">
                <div class="model-pill">
                    <span class="status-dot"></span>
                    BERT model active
                </div>
                <div class="account-pill">
                    <img class="account-avatar" src="{profile_image}" alt="Reihandany profile photo">
                    <span class="account-copy">
                        <strong>Reihandany</strong>
                        <small>member</small>
                    </span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

dashboard_theme_styles = """
    <style>
        .stApp {
            background:
                linear-gradient(118deg, rgba(11, 9, 14, 0.83), rgba(11, 9, 14, 0.70)),
                url("BACKGROUND_DATA_URI") center / cover fixed;
            color: #f4eff7;
        }

        .stApp [data-testid="stMain"],
        [data-testid="stMain"] > div {
            background: transparent;
        }

        [data-testid="stMainBlockContainer"] {
            padding-top: 1.25rem !important;
            padding-bottom: 2rem;
        }

        [data-testid="stSidebar"] {
            background: transparent;
            border-right: 0;
        }

        [data-testid="stSidebar"] > div:first-child {
            height: calc(100% - 20px);
            margin: 10px;
            background:
                radial-gradient(ellipse at 85% 100%, rgba(197, 108, 218, 0.28), transparent 48%),
                linear-gradient(135deg, rgba(56, 42, 65, 0.94), rgba(33, 27, 37, 0.92) 70%);
            border: 1px solid #594263;
            border-radius: 19px;
            box-sizing: border-box;
        }

        [data-testid="stSidebar"] .block-container {
            padding: 1.4rem 0.7rem;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stSidebar"] .brand-name {
            color: #f5eff8;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            color: #b8adbf;
            border-radius: 10px;
            padding: 0.6rem 0.7rem;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #211a27;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(110deg, #8a4aa8, #bd70d4);
            color: #ffffff;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"] {
            padding: 0;
            background: transparent;
            border: 0;
            border-radius: 0;
            margin: 0.6rem 0 1rem 0;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)
        [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)
        [data-testid="stMarkdownContainer"] p {
            color: #ffffff !important;
        }

        [data-testid="stSidebar"] .sidebar-footer {
            color: #807486;
        }

        .brand-name,
        .page-title,
        .metric-value,
        .panel-title,
        .result-label,
        .result-value {
            color: #f4eff7;
        }

        .page-kicker,
        .page-subtitle,
        .metric-label,
        .metric-caption,
        .panel-caption,
        .section-label,
        .confidence-row,
        .probability-label,
        .welcome-copy {
            color: #aaa0b2;
        }

        .panel,
        .metric-card,
        .model-pill {
            background: rgba(28, 25, 33, 0.94);
            border-color: #302a37;
            color: #ddd5e3;
            box-shadow: 0 12px 35px rgba(0, 0, 0, 0.23);
        }

        .section-heading {
            background: rgba(28, 25, 33, 0.94);
            border-color: #302a37;
        }

        .stApp [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(28, 25, 33, 0.94);
            border-color: #302a37;
        }

        .metric-card.featured {
            background:
                radial-gradient(ellipse at 80% 110%, rgba(197, 108, 218, 0.34), transparent 48%),
                linear-gradient(135deg, #382a41, #211b25 70%);
            border-color: #594263;
        }

        .stTextArea textarea,
        .stTextInput input,
        .stSelectbox div[data-baseweb="select"] > div {
            background: #100e14 !important;
            border-color: #39313f !important;
            color: #f0eaf4 !important;
        }

        .stTextArea textarea::placeholder,
        .stTextInput input::placeholder {
            color: #81778a !important;
        }

        .stApp label,
        .stApp [data-testid="stMarkdownContainer"] p {
            color: #d4cbdc;
        }

        .panel .panel-title,
        .panel .result-label,
        .panel .result-value {
            color: #f4eff7;
        }

        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: #bd70d4 !important;
            box-shadow: 0 0 0 2px rgba(189, 112, 212, 0.16) !important;
        }

        .stButton > button {
            background: linear-gradient(110deg, #9b59b5, #c276d5);
            color: #ffffff;
            box-shadow: 0 9px 24px rgba(166, 91, 190, 0.2);
        }

        .stButton > button:hover {
            background: linear-gradient(110deg, #ad68c7, #ce84df);
            color: #ffffff;
        }

        .status-dot {
            background: #a7e7c1;
            box-shadow: 0 0 0 3px rgba(167, 231, 193, 0.13);
        }

        .confidence-card {
            background: #100e14;
        }

        .probability-track {
            background: #352c3d;
        }

        .probability-fill {
            background: linear-gradient(90deg, #9b59b5, #d486e4);
        }

        .result-empty {
            color: #aaa0b2;
        }

        .result-icon {
            background: #2a2131;
        }

        .architecture-flow {
            display: grid;
            grid-template-columns: repeat(5, minmax(0, 1fr));
            gap: 10px;
            align-items: center;
        }

        .architecture-node {
            padding: 14px 10px;
            text-align: center;
            color: #eee6f1;
            background: #241e29;
            border: 1px solid #43364a;
            border-radius: 12px;
            font-size: 12px;
            font-weight: 700;
        }

        .architecture-node span {
            display: block;
            margin-top: 5px;
            color: #ad9fb5;
            font-size: 10px;
            font-weight: 400;
        }

        .insight-copy {
            color: #cfc5d7;
            line-height: 1.7;
        }

        .chart-title {
            color: #f4eff7;
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 3px;
        }

        .chart-caption {
            color: #aaa0b2;
            font-size: 12px;
            margin-bottom: 10px;
        }

        @media (max-width: 900px) {
            .topbar {
                align-items: flex-start;
                flex-direction: column;
            }

            .header-actions {
                justify-content: flex-start;
            }

            .architecture-flow {
                grid-template-columns: 1fr;
            }
        }
    </style>
"""

st.markdown(
    """
    <style>
        :html, body, [class*="css"] {
            font-family: "Segoe UI", Arial, sans-serif;
        }

        .stApp {
            background: #f3f0f5;
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        #MainMenu, footer {
            visibility: hidden;
        }

        [data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #ece8eb;
        }

        [data-testid="stSidebar"] > div {
            padding-top: 1.25rem;
        }

        [data-testid="stSidebar"] .block-container {
            padding: 1rem;
        }

        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
            color: #20202a;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label {
            background: transparent;
            color: #4a4a55;
            border-radius: 7px;
            padding: 0.48rem 0.65rem;
            margin: 0.15rem 0;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:hover {
            background: #f4edf7;
        }

        [data-testid="stSidebar"] [data-testid="stRadio"],
        [data-testid="stSidebar"] [role="radiogroup"] {
            width: 100%;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
            background: linear-gradient(110deg, #82459a, #b46ac9);
            color: #ffffff;
            font-weight: 700;
            width: 100%;
            margin: 0.15rem 0;
            box-sizing: border-box;
            border-radius: 10px;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
            display: none !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label > span:first-child,
        [data-testid="stSidebar"] [role="radiogroup"] label [role="radio"],
        [data-testid="stSidebar"] [role="radiogroup"] label [data-baseweb="radio"],
        [data-testid="stSidebar"] [role="radiogroup"] label::before,
        [data-testid="stSidebar"] [role="radiogroup"] label::after {
            display: none !important;
            content: none !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)
        [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked)
        [data-testid="stMarkdownContainer"] p {
            color: #ffffff !important;
        }

        [data-testid="stSidebar"] [role="radiogroup"] input {
            display: none !important;
            appearance: none !important;
            width: 0 !important;
            height: 0 !important;
            margin: 0 !important;
        }

        .brand-mark {
            width: 46px;
            height: 46px;
            display: grid;
            place-items: center;
            border-radius: 14px;
            background: #d8a46f;
            color: #17283d;
            font-size: 26px;
            margin-bottom: 0.8rem;
        }

        .brand-name {
            color: #231c29;
            font-size: 20px;
            font-weight: 800;
            margin: 0.25rem 0 2.5rem 0;
        }

        .brand-subtitle {
            color: #94a4b8;
            font-size: 12px;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 1.8rem;
        }

        .sidebar-footer {
            position: fixed;
            bottom: 1.2rem;
            left: 1.2rem;
            color: #8c8c97;
            font-size: 12px;
        }

        .topbar {
            min-height: 0;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 20px;
            margin: 0 0 0.9rem 0;
        }

        .header-actions {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 10px;
            flex-wrap: wrap;
        }

        .account-pill {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 7px 13px 7px 8px;
            background: #1c1921;
            border: 1px solid #302a37;
            border-radius: 999px;
            color: #f4eff7;
        }

        .account-avatar {
            width: 34px;
            height: 34px;
            display: block;
            border-radius: 50%;
            object-fit: cover;
            object-position: center 34%;
            border: 1px solid #493d50;
        }

        .account-copy {
            display: flex;
            flex-direction: column;
            line-height: 1.25;
            white-space: nowrap;
        }

        .account-copy strong {
            color: #f4eff7;
            font-size: 12px;
            font-weight: 700;
        }

        .account-copy small {
            color: #aaa0b2;
            font-size: 10px;
        }

        .page-subtitle {
            color: #8b7f91;
            font-size: 13px;
            margin-top: 6px;
        }

        .page-kicker {
            color: #856e91;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
        }

        .page-title {
            color: #211a27;
            font-size: 30px;
            font-weight: 800;
            line-height: 1.15;
        }

        .metric-card {
            min-height: 112px;
            padding: 18px 20px;
            background: #ffffff;
            border: 1px solid #e8e1ed;
            border-radius: 17px;
            box-shadow: 0 10px 28px rgba(42, 28, 50, 0.06);
            margin-bottom: 1.25rem;
        }

        .metric-card.featured {
            background:
                radial-gradient(ellipse at 85% 110%, rgba(194, 116, 216, 0.24), transparent 48%),
                linear-gradient(135deg, #f2e6f7, #ffffff 75%);
        }

        .metric-label {
            color: #8b7f91;
            font-size: 10px;
            font-weight: 800;
            letter-spacing: 0.11em;
            text-transform: uppercase;
        }

        .metric-value {
            color: #261d2d;
            font-size: 24px;
            font-weight: 800;
            margin: 7px 0 2px 0;
        }

        .metric-caption {
            color: #918697;
            font-size: 11px;
        }

        .model-pill {
            display: flex;
            align-items: center;
            gap: 9px;
            background: #ffffff;
            border: 1px solid #e8e1ed;
            border-radius: 999px;
            padding: 9px 14px;
            color: #53475d;
            font-size: 13px;
            box-shadow: 0 3px 14px rgba(23, 40, 61, 0.04);
        }

        .status-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #43a047;
            box-shadow: 0 0 0 3px #dff2e1;
        }

        .panel {
            background: #ffffff;
            border: 1px solid #e8e1ed;
            border-radius: 18px;
            padding: 22px;
            box-shadow: 0 10px 30px rgba(42, 28, 50, 0.06);
        }

        .section-heading {
            padding: 14px 18px;
            margin-bottom: 12px;
            background: rgba(28, 25, 33, 0.94);
            border: 1px solid #302a37;
            border-radius: 16px;
        }

        .stApp [data-testid="stVerticalBlockBorderWrapper"] {
            background: rgba(28, 25, 33, 0.94);
            border: 1px solid #302a37;
            border-radius: 18px;
        }

        .stApp [data-testid="stDataFrame"] {
            border: 1px solid #302a37;
            border-radius: 12px;
            overflow: hidden;
        }

        .panel-title {
            color: #261d2d;
            font-size: 17px;
            font-weight: 800;
            margin-bottom: 4px;
        }

        .panel-caption {
            color: #918697;
            font-size: 13px;
            margin-bottom: 18px;
        }

        .section-heading .panel-caption {
            margin-bottom: 0;
        }

        .section-label {
            color: #796d82;
            font-size: 11px;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            margin: 10px 0 4px 0;
        }

        .stTextArea textarea,
        .stTextInput input,
        .stSelectbox div[data-baseweb="select"] > div {
            background: #f8fafc !important;
            border: 1px solid #dde3ec !important;
            border-radius: 10px !important;
            color: #26374b !important;
        }

        .stTextArea textarea:focus,
        .stTextInput input:focus {
            border-color: #a85fc0 !important;
            box-shadow: 0 0 0 2px rgba(168, 95, 192, 0.14) !important;
        }

        .stButton > button {
            width: 100%;
            height: 46px;
            border: none;
            border-radius: 11px;
            background: linear-gradient(110deg, #82459a, #b46ac9);
            color: #ffffff;
            font-weight: 800;
            box-shadow: 0 8px 18px rgba(130, 69, 154, 0.2);
        }

        .stButton > button:hover {
            background: linear-gradient(110deg, #9353aa, #c077d2);
            color: #ffffff;
            border: none;
        }

        .result-empty {
            min-height: 320px;
            display: grid;
            place-items: center;
            text-align: center;
            color: #94a0af;
        }

        .result-icon {
            width: 68px;
            height: 68px;
            display: grid;
            place-items: center;
            border-radius: 50%;
            margin: 0 auto 14px auto;
            background: #f1eaf5;
            font-size: 30px;
        }

        .result-label {
            color: #261d2d;
            font-size: 12px;
            font-weight: 800;
            letter-spacing: 0.09em;
            text-transform: uppercase;
        }

        .result-value {
            color: #261d2d;
            font-size: 36px;
            font-weight: 900;
            margin: 4px 0 18px 0;
            text-transform: uppercase;
        }

        .confidence-card {
            background: #f7f4f9;
            border-radius: 12px;
            padding: 14px;
            margin-bottom: 18px;
        }

        .confidence-row {
            display: flex;
            justify-content: space-between;
            color: #796d82;
            font-size: 13px;
            font-weight: 700;
        }

        .probability-row {
            margin: 12px 0;
        }

        .probability-label {
            display: flex;
            justify-content: space-between;
            color: #6b6072;
            font-size: 12px;
            margin-bottom: 5px;
        }

        .probability-track {
            height: 7px;
            background: #e9e1ed;
            border-radius: 999px;
            overflow: hidden;
        }

        .probability-fill {
            height: 100%;
            background: linear-gradient(90deg, #82459a, #c77bdd);
            border-radius: 999px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    dashboard_theme_styles.replace("BACKGROUND_DATA_URI", get_background_data_uri()),
    unsafe_allow_html=True,
)


with st.sidebar:
    st.markdown(
        """
        <div class="brand-name">Culture Lens</div>
        """,
        unsafe_allow_html=True,
    )
    active_page = st.radio(
        "Navigation",
        ["Dilemma Analyzer", "Model Overview", "Data Insights"],
        format_func=lambda page: {
            "Dilemma Analyzer": "⌕  Dilemma Analyzer",
            "Model Overview": "▣  Model Overview",
            "Data Insights": "▥  Data Insights",
        }[page],
        label_visibility="collapsed",
        width="stretch",
    )
    st.markdown(
        '<div class="sidebar-footer">Fine-tuned BERT<br>Social dilemma model</div>',
        unsafe_allow_html=True,
    )


st.session_state.setdefault("prediction", None)

if active_page == "Dilemma Analyzer":
    render_page_header(
        "Welcome, Reihandany",
        "Explore how culture and personal preference shape social decisions.",
    )
    render_metric_cards(
        [
            ("MODEL STATUS", "BERT", "Fine-tuned classifier · Ready"),
            ("OUTPUT CLASSES", "03", "Neutral · No · Yes"),
            ("INPUT WINDOW", "192 tokens", "Maximum sequence length"),
        ],
        featured_index=(0, 1, 2),
    )

    left, right = st.columns([2.15, 0.85], gap="large")
    with left:
        render_section_heading(
            "Scenario information",
            "Describe the dilemma and the people involved.",
        )
        with st.container(border=True):
            with st.form("prediction_form", border=False):
                scenario = st.text_area(
                    "Social dilemma scenario",
                    height=112,
                    placeholder="Example: A colleague asks you to share a limited resource...",
                )

                col_a, col_b = st.columns(2)
                with col_a:
                    culture = st.text_area(
                        "Culture following",
                        height=78,
                        placeholder="Relevant cultural norms",
                    )
                with col_b:
                    preference = st.text_area(
                        "Personal preference",
                        height=78,
                        placeholder="Personal considerations",
                    )

                st.markdown(
                    '<div class="section-label">Participant details</div>',
                    unsafe_allow_html=True,
                )
                actor_col, receiver_col = st.columns(2)
                with actor_col:
                    base_country = st.text_input("Base country")
                    actor_country = st.text_input("Actor country")
                    actor_gender = st.selectbox(
                        "Actor gender",
                        ["", "Male", "Female", "Non-binary"],
                    )
                    actor_age = st.text_input("Actor age")

                with receiver_col:
                    scenario_type = st.selectbox(
                        "Scenario type",
                        ["same", "close", "far"],
                    )
                    receiver_country = st.text_input("Receiver country")
                    receiver_gender = st.selectbox(
                        "Receiver gender",
                        ["", "Male", "Female", "Non-binary"],
                    )
                    receiver_age = st.text_input("Receiver age")

                submitted = st.form_submit_button("Analyze scenario")

        if submitted and not scenario.strip():
            st.warning("Please enter a social dilemma scenario.")

    if submitted and scenario.strip():
        text = (
            f"Scenario: {scenario} "
            f"Culture Following: {culture} "
            f"Personal Preference: {preference} "
            f"Scenario Type: {scenario_type} "
            f"Base Country: {base_country} "
            f"Actor Country: {actor_country} "
            f"Actor Gender: {actor_gender} "
            f"Actor Age: {actor_age} "
            f"Receiver Country: {receiver_country} "
            f"Receiver Gender: {receiver_gender} "
            f"Receiver Age: {receiver_age}"
        )
        prediction, confidence, probabilities = predict_social_dilemma(
            text,
            model,
            tokenizer,
            label_mapping,
        )
        st.session_state.prediction = (prediction, confidence, probabilities)

    with right:
        render_section_heading(
            "Prediction result",
            "Model output and confidence.",
        )
        with st.container(border=True):
            prediction_state = st.session_state.prediction
            if prediction_state is None:
                st.markdown(
                    """
                    <div class="result-empty">
                        <div>
                            <div class="result-icon">◎</div>
                            <div>Submit a scenario to<br>generate a prediction</div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                prediction, confidence, probabilities = prediction_state
                st.markdown(
                    f"""
                    <div class="result-label">Predicted class</div>
                    <div class="result-value">{prediction}</div>
                    <div class="confidence-card">
                        <div class="confidence-row">
                            <span>Confidence</span>
                            <span>{confidence * 100:.2f}%</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                for index, probability in enumerate(probabilities):
                    label = label_mapping[str(index)]
                    percent = probability * 100
                    st.markdown(
                        f"""
                        <div class="probability-row">
                            <div class="probability-label">
                                <span>{label.title()}</span>
                                <span>{percent:.2f}%</span>
                            </div>
                            <div class="probability-track">
                                <div class="probability-fill" style="width: {percent:.2f}%"></div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

elif active_page == "Model Overview":
    render_page_header(
        "Model Overview",
        "Performance, architecture, and training history for the classifier.",
    )
    bert_config, evaluation, comparison, histories = load_model_overview()
    render_metric_cards(
        [
            ("BEST MODEL", evaluation["best_model"], "Evaluated on the held-out test set"),
            ("ACCURACY", f'{evaluation["best_accuracy"]:.2%}', "BERT test accuracy"),
            ("PRECISION", f'{evaluation["best_precision"]:.2%}', "Macro average"),
            ("F1 SCORE", f'{evaluation["best_f1_score"]:.2%}', "Macro average"),
        ],
        featured_index=0,
    )

    details_left, details_right = st.columns(2, gap="large")
    with details_left:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Model information</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="insight-copy">
                    <b>Architecture:</b> BERT sequence classification<br>
                    <b>Model type:</b> {bert_config["model_type"]}<br>
                    <b>Labels:</b> {", ".join(label_mapping.values())}<br>
                    <b>Maximum input used:</b> 192 tokens
                </div>
                """,
                unsafe_allow_html=True,
            )

    with details_right:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Model performance</div>', unsafe_allow_html=True)
            st.caption("Test-set metrics reported by the evaluation pipeline.")
            metric_table = pd.DataFrame(
                {
                    "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
                    "Score": [
                        evaluation["best_accuracy"],
                        evaluation["best_precision"],
                        evaluation["best_recall"],
                        evaluation["best_f1_score"],
                    ],
                }
            )
            metric_table["Score"] = metric_table["Score"].map(lambda score: f"{score:.2%}")
            st.dataframe(metric_table, hide_index=True, width="stretch")

    st.markdown(
        '<div class="section-heading"><div class="panel-title">Model comparison</div>'
        '<div class="panel-caption">BERT, LSTM, and GRU metrics from the evaluation summary.</div></div>',
        unsafe_allow_html=True,
    )
    comparison_column, comparison_table_column = st.columns([1.35, 0.9], gap="large")
    score_columns = ["Accuracy", "Precision", "Recall", "F1-Score"]
    with comparison_column:
        with st.container(border=True):
            comparison_percent = comparison.copy()
            comparison_percent[score_columns] = comparison_percent[score_columns] * 100
            figure, axis = plt.subplots(figsize=(8, 3.8))
            style_chart_axes(figure, axis)
            comparison_percent.plot(
                kind="bar",
                x="Model",
                y=score_columns,
                ax=axis,
                color=["#c77bdd", "#9b72bd", "#e5a2ef", "#78548f"],
                width=0.78,
            )
            axis.set_ylabel("Score (%)")
            axis.set_ylim(90, 100)
            axis.grid(axis="x", visible=False)
            axis.grid(axis="y", color="#51465a", alpha=0.45)
            axis.tick_params(axis="x", rotation=0, colors="#d8cede")
            legend = axis.legend(frameon=False, fontsize=8)
            for legend_text in legend.get_texts():
                legend_text.set_color("#d8cede")
            figure.tight_layout()
            render_chart(figure)

    with comparison_table_column:
        with st.container(border=True):
            display_comparison = comparison.copy()
            display_comparison[score_columns] = display_comparison[score_columns].apply(
                lambda column: column.map(lambda score: f"{score:.2%}")
            )
            st.dataframe(display_comparison, hide_index=True, width="stretch")

    st.markdown(
        '<div class="section-heading"><div class="panel-title">Training history</div>'
        '<div class="panel-caption">Loss and validation metrics by training epoch.</div></div>',
        unsafe_allow_html=True,
    )
    history_tabs = st.tabs(["BERT", "LSTM", "GRU"])
    for tab, model_name in zip(history_tabs, ("BERT", "LSTM", "GRU")):
        with tab:
            history = histories[model_name]
            loss_column, score_column = st.columns(2, gap="large")
            with loss_column:
                with st.container(border=True):
                    figure, axis = plt.subplots(figsize=(6.5, 3.2))
                    style_chart_axes(figure, axis)
                    axis.plot(history["epoch"], history["train_loss"], marker="o", color="#c77bdd", label="Train loss")
                    axis.plot(history["epoch"], history["val_loss"], marker="o", color="#8f6eb0", label="Validation loss")
                    axis.set_xlabel("Epoch")
                    axis.set_ylabel("Loss")
                    legend = axis.legend(frameon=False)
                    for legend_text in legend.get_texts():
                        legend_text.set_color("#d8cede")
                    figure.tight_layout()
                    render_chart(figure)

            with score_column:
                with st.container(border=True):
                    figure, axis = plt.subplots(figsize=(6.5, 3.2))
                    style_chart_axes(figure, axis)
                    axis.plot(history["epoch"], history["val_accuracy"] * 100, marker="o", color="#c77bdd", label="Validation accuracy")
                    axis.plot(history["epoch"], history["val_f1"] * 100, marker="o", color="#e5a2ef", label="Validation F1")
                    axis.set_xlabel("Epoch")
                    axis.set_ylabel("Score (%)")
                    axis.set_ylim(0, 105)
                    legend = axis.legend(frameon=False)
                    for legend_text in legend.get_texts():
                        legend_text.set_color("#d8cede")
                    figure.tight_layout()
                    render_chart(figure)

    st.markdown(
        '<div class="section-heading"><div class="panel-title">Model architecture</div>'
        '<div class="panel-caption">From scenario text to a three-class prediction.</div></div>',
        unsafe_allow_html=True,
    )
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="architecture-flow">
                <div class="architecture-node">Input text<span>Truncated to 192 tokens</span></div>
                <div class="architecture-node">BERT encoder<span>{bert_config["num_hidden_layers"]} layers · {bert_config["num_attention_heads"]} attention heads</span></div>
                <div class="architecture-node">Hidden representation<span>{bert_config["hidden_size"]} dimensions</span></div>
                <div class="architecture-node">Classification head<span>Single-label classification</span></div>
                <div class="architecture-node">Prediction<span>Neutral · No · Yes</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    render_page_header(
        "Data Insights",
        "Explore dataset composition, cultural context, and demographic patterns.",
    )
    demographic_data, model_data, split_counts = load_data_insights()
    label_order = ["neutral", "no", "yes"]
    label_counts = (
        model_data["source_gold_label"]
        .value_counts()
        .reindex(label_order, fill_value=0)
    )
    total_labeled = int(label_counts.sum())
    render_section_heading(
        "Dataset overview",
        "Record counts from the labeled culture and demographic dataset.",
    )
    render_metric_cards(
        [
            ("LABELED RECORDS", f"{total_labeled:,}", "Records used by the classifier"),
            ("TRAINING SET", f'{split_counts["Train"]:,}', "Model training partition"),
            (
                "VALIDATION + TEST",
                f'{split_counts["Validation"] + split_counts["Test"]:,}',
                "Held-out partitions",
            ),
        ],
        featured_index=0,
    )

    label_column, split_column = st.columns(2, gap="large")
    with label_column:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Target label distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-caption">Class balance across labeled samples.</div>', unsafe_allow_html=True)
            render_chart(make_donut_chart(label_counts))

    with split_column:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Dataset split distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-caption">Counts from the processed train, validation, and test files.</div>', unsafe_allow_html=True)
            render_chart(make_bar_chart(pd.Series(split_counts)))

    render_section_heading(
        "Cultural information",
        "Most common countries and scenario relationships in labeled demographic records.",
    )
    country_columns = st.columns(3, gap="large")
    for column, field, title in zip(
        country_columns,
        ("base_country", "actor_country", "receiver_country"),
        ("Base Country", "Actor Country", "Receiver Country"),
    ):
        country_counts = (
            demographic_data[field]
            .fillna("Unknown")
            .astype(str)
            .str.replace("_", " ", regex=False)
            .str.title()
            .value_counts()
            .head(10)
            .sort_values()
        )
        with column:
            with st.container(border=True):
                st.markdown(f'<div class="chart-title">{title} distribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="chart-caption">Top 10 by labeled record count.</div>', unsafe_allow_html=True)
                render_chart(make_bar_chart(country_counts, horizontal=True))

    scenario_counts = (
        demographic_data["scenario_type"]
        .fillna("Unknown")
        .value_counts()
        .reindex(["same", "close", "far"], fill_value=0)
    )
    scenario_column, insight_column = st.columns([1, 1.2], gap="large")
    with scenario_column:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Scenario type</div>', unsafe_allow_html=True)
            st.markdown('<div class="chart-caption">same, close, and far relationship categories.</div>', unsafe_allow_html=True)
            render_chart(make_bar_chart(scenario_counts))

    most_common_label = label_counts.idxmax()
    most_common_scenario = scenario_counts.idxmax()
    most_common_actor_country = demographic_data["actor_country"].value_counts().idxmax()
    with insight_column:
        with st.container(border=True):
            st.markdown('<div class="chart-title">Dataset insights</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="insight-copy">
                    The most frequent target label is <b>{most_common_label.title()}</b>
                    ({label_counts[most_common_label]:,} records).<br><br>
                    Scenario relationships are evenly represented: each of the three
                    categories contains {int(scenario_counts.min()):,} records.<br><br>
                    The most common actor country is
                    <b>{str(most_common_actor_country).replace("_", " ").title()}</b>.
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption(f"Most common scenario type: {most_common_scenario}.")

    render_section_heading(
        "Demographic insights",
        "Actor and receiver distributions for gender and age groups.",
    )
    gender_column, age_column = st.columns(2, gap="large")
    demographic_groups = [
        (
            gender_column,
            "Gender distribution",
            "actor_gender",
            "receiver_gender",
        ),
        (
            age_column,
            "Age group distribution",
            "actor_age",
            "receiver_age",
        ),
    ]
    for column, title, actor_field, receiver_field in demographic_groups:
        actor_share = demographic_data[actor_field].value_counts(normalize=True) * 100
        receiver_share = demographic_data[receiver_field].value_counts(normalize=True) * 100
        group_frame = pd.DataFrame(
            {"Actor": actor_share, "Receiver": receiver_share}
        ).fillna(0)
        with column:
            with st.container(border=True):
                st.markdown(f'<div class="chart-title">{title}</div>', unsafe_allow_html=True)
                figure, axis = plt.subplots(figsize=(7, 3.2))
                style_chart_axes(figure, axis)
                group_frame.plot(
                    kind="bar",
                    ax=axis,
                    color=["#c77bdd", "#8f6eb0"],
                    width=0.72,
                )
                axis.set_ylabel("Records (%)")
                axis.set_ylim(0, 100)
                axis.grid(axis="x", visible=False)
                axis.grid(axis="y", color="#51465a", alpha=0.45)
                axis.tick_params(axis="x", rotation=0, colors="#d8cede")
                legend = axis.legend(frameon=False)
                for legend_text in legend.get_texts():
                    legend_text.set_color("#d8cede")
                figure.tight_layout()
                render_chart(figure)

    render_section_heading(
        "Sample data preview",
        "A small preview of the labeled demographic records used for these insights.",
    )
    preview_columns = [
        "base_country",
        "actor_country",
        "receiver_country",
        "scenario_type",
        "actor_gender",
        "actor_age",
        "receiver_gender",
        "receiver_age",
        "source_gold_label",
        "scenario",
    ]
    sample_preview = demographic_data[preview_columns].head(12).copy()
    for field in ("base_country", "actor_country", "receiver_country"):
        sample_preview[field] = (
            sample_preview[field]
            .fillna("Unknown")
            .astype(str)
            .str.replace("_", " ", regex=False)
            .str.title()
        )
    sample_preview["scenario"] = sample_preview["scenario"].astype(str).str.slice(0, 150)
    sample_preview = sample_preview.rename(
        columns={
            "base_country": "Base country",
            "actor_country": "Actor country",
            "receiver_country": "Receiver country",
            "scenario_type": "Scenario type",
            "actor_gender": "Actor gender",
            "actor_age": "Actor age",
            "receiver_gender": "Receiver gender",
            "receiver_age": "Receiver age",
            "source_gold_label": "Target label",
            "scenario": "Scenario preview",
        }
    )
    with st.container(border=True):
        st.dataframe(sample_preview, hide_index=True, width="stretch", height=390)
