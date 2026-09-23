"""
app/pages/signal_explorer.py
=============================
Page 1 — Signal Explorer

Lets the user select a fault type and load condition, then displays:
  - Raw time-domain waveform for a sample window.
  - FFT spectrum with BDF lines overlaid.
  - Educational callout explaining what each element means.
"""

import sys, pathlib
_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for Streamlit

from app.utils import check_raw_data_ready, get_raw_dir
from src import data_loader, preprocessing, visualisation
from src.features import compute_bearing_defect_frequencies


def render():
    st.header("📈 Signal Explorer")
    st.markdown(
        "Explore raw vibration signals and their FFT spectra. "
        "Select a fault type and load condition to compare healthy vs faulty waveforms."
    )

    # ── prerequisite check ────────────────────────────────────────────────────
    if not check_raw_data_ready():
        st.warning(
            "No `.mat` files found in `data/raw/`.  \n"
            "Download CWRU data from https://engineering.case.edu/bearingdatacenter "
            "and place the files there."
        )
        return

    raw_dir  = get_raw_dir()
    mat_files = sorted(raw_dir.glob("*.mat"))

    # ── parse available files ─────────────────────────────────────────────────
    catalogue = []
    for f in mat_files:
        try:
            meta = data_loader.parse_filename(f.name)
            catalogue.append({**meta, "filename": f.name, "path": str(f)})
        except ValueError:
            continue

    if not catalogue:
        st.error("No recognisable CWRU files found.")
        return

    import pandas as pd
    df_cat = pd.DataFrame(catalogue)

    # ── sidebar controls ──────────────────────────────────────────────────────
    with st.sidebar:
        st.subheader("Controls")
        fault_options = sorted(df_cat["label"].unique())
        fault_type    = st.selectbox("Fault type", fault_options)
        load_options  = sorted(df_cat[df_cat["label"] == fault_type]["load_hp"].unique())
        load_hp       = st.selectbox("Load condition (HP)", load_options)
        window_size   = st.select_slider("Window size (samples)", [512, 1024, 2048], value=1024)
        window_idx    = st.slider("Window index", 0, 50, 0)
        rpm           = st.slider("Shaft speed (RPM)", 1700, 1800, 1750, step=10)
        show_bdf      = st.toggle("Show BDF marker lines", value=True)

    # ── load selected file ────────────────────────────────────────────────────
    row = df_cat[(df_cat["label"] == fault_type) & (df_cat["load_hp"] == load_hp)].iloc[0]
    mat     = data_loader.load_mat_file(row["path"])
    signal  = data_loader.extract_signal(mat)
    windows = preprocessing.remove_dc_offset(
        data_loader.segment_signal(signal, window_size=window_size, overlap=0.5)
    )
    w_idx   = min(window_idx, len(windows) - 1)
    window  = windows[w_idx]

    bdf = compute_bearing_defect_frequencies(rpm) if show_bdf else None

    # ── comparison: also load Normal_0 if fault is not Normal ─────────────────
    normal_rows = df_cat[(df_cat["label"] == "Normal") & (df_cat["load_hp"] == 0)]
    show_comparison = fault_type != "Normal" and len(normal_rows) > 0

    # ── layout ────────────────────────────────────────────────────────────────
    st.subheader(f"{fault_type} (load {load_hp} HP) — Window {w_idx}")

    if show_comparison:
        mat_n   = data_loader.load_mat_file(normal_rows.iloc[0]["path"])
        sig_n   = data_loader.extract_signal(mat_n)
        wins_n  = preprocessing.remove_dc_offset(
            data_loader.segment_signal(sig_n, window_size=window_size, overlap=0.5)
        )
        fig = visualisation.plot_signal_vs_spectrum(
            wins_n[w_idx], window, fs=12_000, bdf=bdf, fault_label=fault_type
        )
        st.pyplot(fig, use_container_width=True)
    else:
        col1, col2 = st.columns(2)
        with col1:
            fig_t = visualisation.plot_raw_signal(window, fs=12_000,
                                                  title=f"{fault_type} — time domain")
            st.pyplot(fig_t, use_container_width=True)
        with col2:
            fig_f = visualisation.plot_fft_spectrum(window, fs=12_000, bdf=bdf,
                                                    title=f"{fault_type} — FFT spectrum")
            st.pyplot(fig_f, use_container_width=True)

    # ── BDF table ─────────────────────────────────────────────────────────────
    if show_bdf:
        bdf_data = compute_bearing_defect_frequencies(rpm)
        with st.expander("📐 Bearing Defect Frequencies at this RPM"):
            st.markdown(f"""
| Frequency | Value | Fault type |
|---|---|---|
| **BPFO** (Ball-Pass Outer race) | `{bdf_data['bpfo_hz']:.2f} Hz` | Outer-race fault |
| **BPFI** (Ball-Pass Inner race) | `{bdf_data['bpfi_hz']:.2f} Hz` | Inner-race fault |
| **BSF**  (Ball Spin Frequency)  | `{bdf_data['bsf_hz']:.2f} Hz`  | Rolling-ball fault |

Solid dashed lines mark the fundamental frequency;  
dotted lines mark the 2× harmonic.
""")

    with st.expander("📖 How to read this plot"):
        st.markdown("""
**Time domain (left):**  
A healthy signal looks like random noise.  
A faulty signal shows regular **impulses** — sharp amplitude spikes repeating at the bearing defect period.

**FFT spectrum (right):**  
The spectrum shows how much energy the signal carries at each frequency.  
A fault produces a **tall, narrow spike** exactly at the BPFO, BPFI, or BSF frequency predicted from bearing geometry.  
If the spike lines up with a dashed BDF line, that fault type is present.
""")

    # ── signal statistics ─────────────────────────────────────────────────────
    with st.expander("📊 Window statistics"):
        from src.features import compute_time_features
        df_feat = compute_time_features(window[np.newaxis, :])
        st.dataframe(df_feat.round(4).T.rename(columns={0: "value"}),
                     use_container_width=True)
