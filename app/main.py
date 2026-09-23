"""
app/main.py
===========
Streamlit entry point.  Run with:  streamlit run app/main.py
"""

import sys
import pathlib

# Ensure project root is importable when launched from the app/ directory
_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

# ---------------------------------------------------------------------------
# Page config — MUST be the first Streamlit call
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Machine Fault Detection",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from app.pages import signal_explorer, feature_inspection, model_dashboard

# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("⚙️ Machine Fault Detection")
    st.caption("Educational bearing-fault analysis · CWRU vibration data")
    st.divider()

    page = st.radio(
        "Navigate to",
        options=["📈 Signal Explorer", "🔬 Feature Inspection", "🤖 Model Dashboard"],
        index=0,
    )

    st.divider()
    st.markdown(
        "**Dataset:** [CWRU Bearing Data]"
        "(https://engineering.case.edu/bearingdatacenter)  \n"
        "Place `.mat` files in `data/raw/` and run  \n"
        "`notebooks/03_feature_extraction.ipynb` before using this app."
    )
    st.caption("v1.0  ·  Sprint 4")

# ---------------------------------------------------------------------------
# Page routing
# ---------------------------------------------------------------------------
if page == "📈 Signal Explorer":
    signal_explorer.render()
elif page == "🔬 Feature Inspection":
    feature_inspection.render()
elif page == "🤖 Model Dashboard":
    model_dashboard.render()
