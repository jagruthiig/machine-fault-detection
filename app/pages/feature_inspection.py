"""
app/pages/feature_inspection.py
================================
Page 2 — Feature Inspection

Allows the user to:
  - Compare per-feature distributions across fault classes (box plots).
  - View the feature correlation heatmap.
  - Explore class separability in an interactive 2-D PCA scatter.
  - Browse a statistics summary table.
"""

import sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")

from app.utils import check_data_ready, load_feature_data
from src import visualisation
from src.features import ALL_FEATURE_NAMES, TIME_FEATURE_NAMES, FREQ_FEATURE_NAMES
from src.preprocessing import fit_scaler, scale_features


def render():
    st.header("🔬 Feature Inspection")
    st.markdown(
        "Explore how the 20 extracted features differ across fault classes. "
        "Use the PCA scatter to see class separability before any model is trained."
    )

    if not check_data_ready():
        st.warning(
            "Feature CSVs not found in `data/features/`.  \n"
            "Run `notebooks/03_feature_extraction.ipynb` first."
        )
        return

    data = load_feature_data()
    import pandas as pd
    df_all = pd.concat([data["df_train"], data["df_val"], data["df_test"]], ignore_index=True)

    # ── tabs ─────────────────────────────────────────────────────────────────
    tab_dist, tab_corr, tab_pca, tab_stats = st.tabs(
        ["📦 Distributions", "🔥 Correlation", "🌐 PCA Scatter", "📋 Statistics"]
    )

    # ─────────────────── Tab 1: Feature distributions ────────────────────────
    with tab_dist:
        st.subheader("Feature distributions by fault class")
        with st.sidebar:
            st.subheader("Feature Inspection")
            feat_group = st.radio("Feature group",
                                  ["Time-domain", "Frequency-domain", "All"])
            if feat_group == "Time-domain":
                feat_list = TIME_FEATURE_NAMES
            elif feat_group == "Frequency-domain":
                feat_list = FREQ_FEATURE_NAMES
            else:
                feat_list = ALL_FEATURE_NAMES

            selected_feat = st.selectbox("Feature to plot", feat_list)

        fig = visualisation.plot_feature_distributions(df_all, selected_feat)
        st.pyplot(fig, use_container_width=True)

        with st.expander(f"📖 About **{selected_feat}**"):
            explanations = {
                "rms":              "Root Mean Square — overall vibration energy. Rises with fault severity.",
                "peak":             "Maximum absolute amplitude in the window.",
                "peak_to_peak":     "Full swing (max − min). Sensitive to impulsive events.",
                "crest_factor":     "Peak / RMS. Impulsive faults push this well above √2 ≈ 1.41.",
                "kurtosis":         "4th statistical moment. Healthy ≈ 3 (Gaussian); faulty bearings → 10–30. The single most diagnostic time-domain feature.",
                "skewness":         "3rd moment — asymmetry of the amplitude distribution.",
                "variance":         "Energy dispersion around the zero mean.",
                "shape_factor":     "RMS / mean(|x|) — captures waveform shape.",
                "impulse_factor":   "Peak / mean(|x|) — complementary impulsiveness measure.",
                "clearance_factor": "Peak / (mean(√|x|))² — sensitive to early-stage faults.",
                "spectral_centroid":"Amplitude-weighted average frequency. Shifts upward when high-frequency fault harmonics appear.",
                "spectral_variance":"Energy spread of the spectrum around its centroid.",
                "spectral_kurtosis":"Detects narrow high-energy spectral spikes from bearing harmonics.",
                "spectral_entropy": "Shannon entropy of the normalised spectrum. Healthy ≈ high entropy (uniform); faults → low entropy (concentrated energy).",
                "band_energy_ratio":"Energy near the BPFO frequency / total energy.",
                "bpfo_amplitude":   "FFT magnitude at the Ball-Pass Frequency Outer-race. Spikes for outer-race faults.",
                "bpfi_amplitude":   "FFT magnitude at the Ball-Pass Frequency Inner-race. Spikes for inner-race faults.",
                "bsf_amplitude":    "FFT magnitude at the Ball Spin Frequency. Spikes for ball faults.",
                "peak_frequency":   "Frequency of the single largest FFT peak.",
                "top5_peak_energy_sum": "Sum of the 5 largest FFT magnitudes — captures harmonic structure.",
            }
            st.markdown(explanations.get(selected_feat, "No description available."))

    # ─────────────────── Tab 2: Correlation heatmap ──────────────────────────
    with tab_corr:
        st.subheader("Feature correlation matrix")
        st.markdown(
            "Highly correlated features (|r| > 0.8) carry redundant information.  \n"
            "**Peak** and **Peak-to-Peak** are expected to be strongly correlated."
        )
        fig = visualisation.plot_feature_correlation_heatmap(df_all[ALL_FEATURE_NAMES])
        st.pyplot(fig, use_container_width=True)

    # ─────────────────── Tab 3: PCA scatter ──────────────────────────────────
    with tab_pca:
        st.subheader("PCA — 2-D feature space")
        st.markdown(
            "Principal Component Analysis compresses the 20 features to 2 dimensions.  \n"
            "If clusters of different colours separate, the features are discriminative."
        )
        X_all = np.vstack([data["X_train"], data["X_val"], data["X_test"]])
        y_all = np.concatenate([data["y_train"], data["y_val"], data["y_test"]])

        pca_dims = st.radio("PCA dimensions", [2, 3], horizontal=True)
        fig_pca  = visualisation.plot_pca_scatter(X_all, y_all, n_components=pca_dims)
        st.plotly_chart(fig_pca, use_container_width=True)

        with st.expander("📖 What is PCA?"):
            st.markdown("""
PCA finds the directions in the 20-dimensional feature space along which the data varies the most.  
The first two principal components (PC1 and PC2) are plotted on the axes.  
Each dot is one window; the colour shows its true fault class.

**If the coloured clusters are well-separated**, the features carry enough signal for a classifier to distinguish fault types.  
**If the clusters overlap**, the features are not discriminative enough and more/better features are needed.
""")

    # ─────────────────── Tab 4: Statistics table ─────────────────────────────
    with tab_stats:
        st.subheader("Feature statistics by class")
        summary = (
            df_all.groupby("label")[ALL_FEATURE_NAMES]
            .agg(["mean", "std"])
            .round(4)
        )
        # Flatten multi-level columns for display
        summary.columns = [f"{feat} ({stat})" for feat, stat in summary.columns]
        st.dataframe(summary.T, use_container_width=True)
