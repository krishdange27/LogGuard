import os
import requests
import streamlit as st

st.set_page_config(page_title="LogGuard", page_icon="🛡️", layout="wide")

API_URL = st.sidebar.text_input(
    "LogGuard API URL",
    value=os.getenv("LOGGUARD_API_URL", "http://localhost:8000"),
)

st.title("🛡️ LogGuard")
st.caption("HDFS log anomaly detection")

page = st.sidebar.radio("Navigation", ["Overview", "Log Analysis"])

if page == "Overview":
    st.subheader("Service status")
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        info = requests.get(f"{API_URL}/model-info", timeout=10).json()
        st.metric("API status", health["status"])
        st.metric("Detection threshold", f'{info["threshold"]:.6f}')
        st.write("Model:", info["model"])
        st.write("Input format:", info["input_format"])
    except requests.RequestException:
        st.error("Cannot connect to the LogGuard API.")

else:
    st.subheader("Analyze an HDFS event sequence")
    st.info(
        "Paste an HDFS event sequence in the encoded format expected by "
        "the selected model. Arbitrary raw HDFS log lines are not supported yet."
    )
    event_sequence = st.text_area(
        "Encoded HDFS event sequence",
        height=220,
        placeholder="<|sep|>0 ... <|sep|>6 ...",
    )

    if st.button("Analyze", type="primary"):
        if not event_sequence.strip():
            st.warning("Enter an event sequence first.")
        else:
            try:
                response = requests.post(
                    f"{API_URL}/predict",
                    json={"event_sequence": event_sequence},
                    timeout=120,
                )
                response.raise_for_status()
                result = response.json()
                col1, col2, col3 = st.columns(3)
                col1.metric("Prediction", result["prediction"])
                col2.metric("Anomaly score", f'{result["anomaly_score"]:.6f}')
                col3.metric("Threshold", f'{result["threshold"]:.6f}')
                if result["prediction"] == "Anomaly":
                    st.error("Anomalous sequence detected.")
                else:
                    st.success("Sequence classified as normal.")
            except requests.HTTPError as error:
                st.error(f"API error: {error.response.text}")
            except requests.RequestException:
                st.error("Could not reach the LogGuard API.")
