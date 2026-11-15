import os
from pathlib import Path

import requests
import streamlit as st

st.set_page_config(
    page_title="LogGuard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = os.getenv("LOGGUARD_API_URL", "http://localhost:8000").rstrip("/")
EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# -------------------- STYLE --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f5f7fa;
    color: #172033;
}

header[data-testid="stHeader"] {
    background: #f5f7fa;
}

[data-testid="stSidebar"] {
    background: #ffffff;
    border-right: 1px solid #e5e9f0;
}

[data-testid="stSidebar"] * {
    color: #263449;
}

.block-container {
    padding-top: 2.5rem;
    max-width: 1250px;
}

h1, h2, h3 {
    color: #172033 !important;
    letter-spacing: -0.5px;
}

p, label, .stMarkdown {
    color: #475569;
}

.brand {
    font-size: 25px;
    font-weight: 800;
    color: #172033;
    letter-spacing: -1px;
}

.brand span {
    color: #2563eb;
}

.page-heading {
    font-size: 29px;
    font-weight: 750;
    color: #172033;
    margin-bottom: 5px;
}

.page-subtitle {
    font-size: 14px;
    color: #64748b;
    margin-bottom: 28px;
}

.section-heading {
    font-size: 12px;
    font-weight: 700;
    color: #64748b;
    letter-spacing: 1.2px;
    margin: 25px 0 13px;
}

.metric-card {
    background: #ffffff;
    border: 1px solid #e5e9f0;
    border-radius: 12px;
    padding: 20px;
    min-height: 112px;
}

.metric-label {
    font-size: 12px;
    color: #64748b;
    margin-bottom: 12px;
}

.metric-value {
    font-size: 23px;
    font-weight: 750;
    color: #172033;
    overflow-wrap: anywhere;
}

.info-card {
    background: #ffffff;
    border: 1px solid #e5e9f0;
    border-radius: 12px;
    padding: 18px;
    min-height: 95px;
}

div[data-testid="stTextArea"] textarea {
    background: #ffffff;
    color: #172033;
    border: 1px solid #cbd5e1;
    border-radius: 9px;
    font-family: monospace;
    font-size: 13px;
}

div[data-testid="stSelectbox"] > div > div {
    background: #ffffff;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

div[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #e5e9f0;
    border-radius: 12px;
    padding: 16px;
}

div[data-testid="stMetricLabel"] {
    color: #64748b;
}

div[data-testid="stMetricValue"] {
    color: #172033;
}

hr {
    border-color: #e5e9f0;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# -------------------- HELPERS --------------------

def get_service_info():
    try:
        health = requests.get(f"{API_URL}/health", timeout=5)
        health.raise_for_status()

        model = requests.get(f"{API_URL}/model-info", timeout=10)
        model.raise_for_status()

        return health.json(), model.json(), None
    except requests.RequestException as error:
        return None, None, str(error)


# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown(
        '<div class="brand">Log<span>Guard</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("HDFS ANOMALY DETECTION")
    st.divider()

    page = st.radio(
        "WORKSPACE",
        ["Overview", "Log Analysis"],
        label_visibility="visible",
    )

    st.divider()
    st.caption("API ENDPOINT")
    st.code(API_URL, language=None)

    if st.button("Refresh status", use_container_width=True):
        st.rerun()


# -------------------- OVERVIEW --------------------

if page == "Overview":

    st.markdown(
        '<div class="page-heading">Overview</div>'
        '<div class="page-subtitle">System status and model information</div>',
        unsafe_allow_html=True,
    )

    health, info, error = get_service_info()

    if error:
        st.error("Backend is unavailable. Check your services.")
        st.caption(error)
    else:
        a, b, c = st.columns(3)

        with a:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">API STATUS</div>'
                f'<div class="metric-value">{health.get("status", "Unknown").upper()}</div></div>',
                unsafe_allow_html=True,
            )

        with b:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">MODEL</div>'
                f'<div class="metric-value">Pythia-14M</div></div>',
                unsafe_allow_html=True,
            )

        with c:
            st.markdown(
                f'<div class="metric-card"><div class="metric-label">THRESHOLD</div>'
                f'<div class="metric-value">{info.get("threshold", 0):.4f}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-heading">MODEL DETAILS</div>',
                    unsafe_allow_html=True)

        left, right = st.columns(2)

        with left:
            st.markdown(
                f'<div class="info-card"><div class="metric-label">MODEL REPOSITORY</div>'
                f'<div class="metric-value" style="font-size:15px">{info.get("model", "Unknown")}</div></div>',
                unsafe_allow_html=True,
            )

        with right:
            st.markdown(
                f'<div class="info-card"><div class="metric-label">INPUT FORMAT</div>'
                f'<div class="metric-value" style="font-size:15px">{info.get("input_format", "Encoded HDFS sequence")}</div></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="section-heading">QUICK ACCESS</div>',
                    unsafe_allow_html=True)
        st.write("Inspect an encoded HDFS event sequence using the analysis workspace.")
        st.caption("Use the built-in samples or provide your own supported input.")


# -------------------- LOG ANALYSIS --------------------

else:

    st.markdown(
        '<div class="page-heading">Log Analysis</div>'
        '<div class="page-subtitle">Submit an HDFS event sequence for anomaly detection</div>',
        unsafe_allow_html=True,
    )

    st.info(
        "Submit an encoded HDFS event sequence. "
        "The model will independently classify the input."
    )

    if "event_sequence" not in st.session_state:
        st.session_state.event_sequence = ""

    col1, col2 = st.columns([5, 1])

    with col1:
        st.markdown("**Input sequence**")

    with col2:
        if st.button("Load Demo", use_container_width=True):
            import random

            demo_files = [
                "normal_sequence.txt",
                "anomaly_sequence.txt",
            ]
            selected = random.choice(demo_files)
            path = EXAMPLES / selected

            if path.exists():
                st.session_state.event_sequence = path.read_text().strip()
                st.rerun()
            else:
                st.error("Demo sequence not found.")

    sequence = st.text_area(
        "Encoded HDFS sequence",
        key="event_sequence",
        height=250,
        placeholder="Paste your encoded HDFS event sequence here...",
        label_visibility="collapsed",
    )

    st.caption("Supported format: encoded HDFS event sequences")

    analyze = st.button("Analyze sequence", type="primary")

    if analyze:
        if not sequence.strip():
            st.warning("Please enter a sequence first.")
        else:
            with st.spinner("Analyzing sequence..."):
                try:
                    response = requests.post(
                        f"{API_URL}/predict",
                        json={"event_sequence": sequence},
                        timeout=120,
                    )
                    response.raise_for_status()
                    result = response.json()

                    score = result["anomaly_score"]
                    threshold = result["threshold"]
                    prediction = result["prediction"]

                    st.divider()
                    st.markdown("### Analysis result")

                    if prediction == "Anomaly":
                        st.error("ANOMALY DETECTED")
                    else:
                        st.success("NORMAL")

                    a, b, c = st.columns(3)
                    a.metric("Prediction", prediction)
                    b.metric("Anomaly score", f"{score:.6f}")
                    c.metric("Threshold", f"{threshold:.6f}")

                    st.caption("Anomaly score compared with the calibrated threshold")

                    st.progress(
                        min(score / max(threshold, score, 1e-9), 1.0)
                    )

                except requests.HTTPError as error:
                    st.error(f"API error: {error.response.text}")
                except requests.RequestException:
                    st.error("Unable to connect to the backend.")
