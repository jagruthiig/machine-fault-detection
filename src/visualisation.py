"""
src/visualisation.py
====================
Reusable plotting functions for vibration signals and model results.

All functions return a Matplotlib Figure or a Plotly Figure so they can be
embedded in notebooks with ``plt.show()`` or in Streamlit with
``st.pyplot()`` / ``st.plotly_chart()``.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as mcolors
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc as sklearn_auc

from src.preprocessing import apply_hann_window

# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------

_CLASS_COLOURS = {
    "Normal":     "#3b82d4",
    "Inner Race": "#e05555",
    "Outer Race": "#e09c2e",
    "Ball":       "#34a853",
}
_FALLBACK_COLOURS = list(mcolors.TABLEAU_COLORS.values())

def _class_colour(label: str) -> str:
    return _CLASS_COLOURS.get(label, _FALLBACK_COLOURS[hash(label) % len(_FALLBACK_COLOURS)])


# ---------------------------------------------------------------------------
# Signal plots
# ---------------------------------------------------------------------------

def plot_raw_signal(
    signal: np.ndarray,
    fs: int = 12_000,
    title: str = "Raw Vibration Signal",
    max_samples: int = 4096,
    colour: str = "#3b82d4",
) -> plt.Figure:
    """Plot a 1-D acceleration signal against a time axis.

    Parameters
    ----------
    signal : np.ndarray  — 1-D array of acceleration values.
    fs     : int         — sampling frequency in Hz.
    title  : str         — figure title.
    max_samples : int    — truncate to this many samples for readability.
    colour : str         — line colour.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n  = min(len(signal), max_samples)
    t  = np.arange(n) / fs * 1000   # ms
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(t, signal[:n], lw=0.6, color=colour)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Acceleration (g)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, lw=0.35, alpha=0.5)
    fig.tight_layout()
    return fig


def plot_fft_spectrum(
    signal: np.ndarray,
    fs: int = 12_000,
    bdf: dict = None,
    title: str = "FFT Spectrum",
    apply_hann: bool = True,
    colour: str = "#3b82d4",
    xlim_hz: float = 6_000,
) -> plt.Figure:
    """Plot the single-sided FFT magnitude spectrum of a signal window.

    Parameters
    ----------
    signal     : np.ndarray  — 1-D window.
    fs         : int         — sampling frequency in Hz.
    bdf        : dict | None — optional keys ``bpfo_hz``, ``bpfi_hz``, ``bsf_hz``.
    title      : str         — figure title.
    apply_hann : bool        — apply Hann taper before FFT (recommended).
    colour     : str         — spectrum line colour.
    xlim_hz    : float       — upper frequency limit of the x-axis.

    Returns
    -------
    matplotlib.figure.Figure
    """
    w = signal.copy().astype(np.float64)
    if apply_hann:
        w = w * np.hanning(len(w))
    mag   = 2 / len(w) * np.abs(np.fft.rfft(w))
    freqs = np.fft.rfftfreq(len(w), d=1.0 / fs)

    fig, ax = plt.subplots(figsize=(11, 3))
    ax.plot(freqs, mag, lw=0.6, color=colour)

    if bdf:
        _bdf_markers = [
            ("bpfo_hz", "BPFO", "#e05555"),
            ("bpfi_hz", "BPFI", "#34a853"),
            ("bsf_hz",  "BSF",  "#e09c2e"),
        ]
        for key, name, c in _bdf_markers:
            if key in bdf:
                ax.axvline(bdf[key],   color=c, lw=1.2, ls="--", alpha=0.9,
                           label=f"{name} = {bdf[key]:.1f} Hz")
                ax.axvline(2*bdf[key], color=c, lw=0.6, ls=":", alpha=0.5)
        ax.legend(fontsize=8, loc="upper right")

    ax.set_xlim(0, min(xlim_hz, fs / 2))
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title(title, fontsize=11)
    ax.grid(True, lw=0.35, alpha=0.5)
    fig.tight_layout()
    return fig


def plot_signal_vs_spectrum(
    signal_normal: np.ndarray,
    signal_fault: np.ndarray,
    fs: int = 12_000,
    bdf: dict = None,
    fault_label: str = "Fault",
) -> plt.Figure:
    """2×2 grid: time-domain (left) and FFT spectrum (right) for normal vs fault.

    Parameters
    ----------
    signal_normal : np.ndarray — one DC-corrected window from a healthy recording.
    signal_fault  : np.ndarray — one DC-corrected window from a faulty recording.
    fs            : int        — sampling frequency in Hz.
    bdf           : dict | None — bearing defect frequencies for annotation.
    fault_label   : str        — label used for the faulty window title.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n = len(signal_normal)
    t = np.arange(n) / fs * 1000

    def _fft_mag(w):
        w = w * np.hanning(len(w))
        return 2 / len(w) * np.abs(np.fft.rfft(w))

    freqs   = np.fft.rfftfreq(n, d=1.0 / fs)
    mag_n   = _fft_mag(signal_normal)
    mag_f   = _fft_mag(signal_fault)

    fig, axes = plt.subplots(2, 2, figsize=(13, 6))

    # Time-domain row
    for ax, sig, title, colour in [
        (axes[0, 0], signal_normal, "Healthy — time domain",      "#3b82d4"),
        (axes[1, 0], signal_fault,  f"{fault_label} — time domain", "#e05555"),
    ]:
        ax.plot(t, sig, lw=0.6, color=colour)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Acceleration (g)")
        ax.grid(True, lw=0.3, alpha=0.4)

    # Spectrum row
    for ax, mag, title, colour in [
        (axes[0, 1], mag_n, "Healthy — FFT spectrum",      "#3b82d4"),
        (axes[1, 1], mag_f, f"{fault_label} — FFT spectrum", "#e05555"),
    ]:
        ax.plot(freqs, mag, lw=0.6, color=colour)
        if bdf:
            for key, name, c in [("bpfo_hz","BPFO","#e05555"),
                                  ("bpfi_hz","BPFI","#34a853"),
                                  ("bsf_hz", "BSF", "#e09c2e")]:
                if key in bdf:
                    ax.axvline(bdf[key], color=c, lw=1.0, ls="--", alpha=0.85,
                               label=f"{name}={bdf[key]:.0f}Hz")
            ax.legend(fontsize=7, loc="upper right")
        ax.set_xlim(0, min(3000, fs / 2))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")
        ax.grid(True, lw=0.3, alpha=0.4)

    fig.suptitle("Healthy vs Fault — Time Domain & FFT Spectrum", fontsize=11)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Feature inspection plots
# ---------------------------------------------------------------------------

def plot_feature_distributions(
    df: pd.DataFrame,
    feature: str,
    label_col: str = "label",
) -> plt.Figure:
    """Box plot of a single feature across fault classes.

    Parameters
    ----------
    df        : pd.DataFrame — feature matrix with a label column.
    feature   : str          — column name of the feature to plot.
    label_col : str          — column name containing fault class labels.

    Returns
    -------
    matplotlib.figure.Figure
    """
    labels = sorted(df[label_col].unique())
    groups = [df.loc[df[label_col] == lbl, feature].values for lbl in labels]
    colours = [_class_colour(lbl) for lbl in labels]

    fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.5), 4))
    bp = ax.boxplot(
        groups, labels=labels, patch_artist=True,
        medianprops=dict(color="black", lw=1.5),
        flierprops=dict(marker=".", markersize=2, alpha=0.3),
    )
    for patch, colour in zip(bp["boxes"], colours):
        patch.set_facecolor(colour)
        patch.set_alpha(0.75)

    ax.set_title(f"{feature.replace('_', ' ').title()} by Fault Class", fontsize=11)
    ax.set_ylabel(feature)
    ax.tick_params(axis="x", rotation=15)
    ax.grid(True, axis="y", lw=0.35, alpha=0.5)
    fig.tight_layout()
    return fig


def plot_feature_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Annotated correlation heatmap of all numeric features.

    Parameters
    ----------
    df : pd.DataFrame — feature matrix (non-numeric columns are dropped).

    Returns
    -------
    matplotlib.figure.Figure
    """
    num_df = df.select_dtypes(include=[np.number])
    corr   = num_df.corr()
    n      = len(corr)

    fig, ax = plt.subplots(figsize=(max(8, n * 0.55), max(6, n * 0.5)))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

    ax.set_xticks(range(n));  ax.set_yticks(range(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)

    for i in range(n):
        for j in range(n):
            val = corr.values[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center",
                    fontsize=6, color="white" if abs(val) > 0.7 else "black")

    ax.set_title("Feature Correlation Matrix", fontsize=11)
    fig.tight_layout()
    return fig


def plot_pca_scatter(
    X: np.ndarray,
    y,
    n_components: int = 2,
    title: str = "PCA — Feature Space",
) -> go.Figure:
    """Interactive 2-D (or 3-D) PCA scatter plot coloured by class label.

    Parameters
    ----------
    X            : np.ndarray   — scaled feature matrix.
    y            : array-like   — class labels.
    n_components : int          — 2 for 2-D, 3 for 3-D scatter.
    title        : str          — figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    n_components = min(n_components, X.shape[1], 3)
    pca   = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    var_exp = pca.explained_variance_ratio_ * 100

    df_plot = pd.DataFrame(
        X_pca,
        columns=[f"PC{i+1} ({var_exp[i]:.1f}%)" for i in range(n_components)],
    )
    df_plot["label"] = np.asarray(y)

    colour_map = {lbl: _class_colour(lbl) for lbl in df_plot["label"].unique()}

    if n_components == 3:
        cols = df_plot.columns[:3].tolist()
        fig = px.scatter_3d(df_plot, x=cols[0], y=cols[1], z=cols[2],
                            color="label", color_discrete_map=colour_map,
                            title=title, opacity=0.7,
                            template="simple_white")
    else:
        cols = df_plot.columns[:2].tolist()
        fig = px.scatter(df_plot, x=cols[0], y=cols[1],
                         color="label", color_discrete_map=colour_map,
                         title=title, opacity=0.75,
                         template="simple_white")

    fig.update_traces(marker=dict(size=4))
    fig.update_layout(legend_title_text="Fault Class", height=500)
    return fig


# ---------------------------------------------------------------------------
# Model evaluation plots
# ---------------------------------------------------------------------------

def plot_confusion_matrix(cm: np.ndarray, class_names: list) -> plt.Figure:
    """Annotated heatmap of a confusion matrix.

    Parameters
    ----------
    cm          : np.ndarray  — square confusion matrix from sklearn.
    class_names : list of str — ordered class names.

    Returns
    -------
    matplotlib.figure.Figure
    """
    n   = len(class_names)
    fig, ax = plt.subplots(figsize=(max(4, n * 1.2), max(3.5, n * 1.1)))
    im  = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n));  ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)

    thresh = cm.max() / 2.0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    fontsize=10, color="white" if cm[i, j] > thresh else "black")

    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    ax.set_title("Confusion Matrix", fontsize=11)
    fig.tight_layout()
    return fig


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: list,
    top_n: int = 20,
) -> plt.Figure:
    """Horizontal bar chart of Random Forest feature importances.

    Parameters
    ----------
    importances   : np.ndarray  — ``feature_importances_`` from RandomForestClassifier.
    feature_names : list of str — feature names (same order as importances).
    top_n         : int         — show only the top N features.

    Returns
    -------
    matplotlib.figure.Figure
    """
    idx  = np.argsort(importances)[-top_n:]
    vals = importances[idx]
    names = [feature_names[i].replace("_", " ").title() for i in idx]

    fig, ax = plt.subplots(figsize=(7, max(3, top_n * 0.35)))
    bars = ax.barh(names, vals, color="#3b82d4", alpha=0.85)
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xlabel("Mean Impurity Decrease")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)", fontsize=11)
    ax.set_xlim(0, vals.max() * 1.18)
    ax.grid(True, axis="x", lw=0.35, alpha=0.5)
    fig.tight_layout()
    return fig


def plot_anomaly_scores(
    scores: np.ndarray,
    y_true: np.ndarray,
    threshold: float = None,
    title: str = "Anomaly Scores",
) -> go.Figure:
    """Interactive scatter of anomaly scores coloured by true class.

    Parameters
    ----------
    scores    : np.ndarray  — anomaly scores (higher = more anomalous).
    y_true    : np.ndarray  — binary labels: 0 = normal, 1 = faulty.
    threshold : float | None — draw a dashed horizontal threshold line if given.
    title     : str         — figure title.

    Returns
    -------
    plotly.graph_objects.Figure
    """
    labels = np.where(y_true == 0, "Normal", "Faulty")
    df_plot = pd.DataFrame({"sample": np.arange(len(scores)),
                            "score":  scores, "true_label": labels})

    colour_map = {"Normal": "#3b82d4", "Faulty": "#e05555"}
    fig = px.scatter(df_plot, x="sample", y="score", color="true_label",
                     color_discrete_map=colour_map,
                     labels={"sample": "Sample index", "score": "Anomaly score"},
                     title=title, template="simple_white", opacity=0.6)
    fig.update_traces(marker=dict(size=4))

    if threshold is not None:
        fig.add_hline(y=threshold, line_dash="dash", line_color="black",
                      annotation_text=f"Threshold = {threshold:.3f}",
                      annotation_position="top right")

    fig.update_layout(legend_title_text="True Label", height=420)
    return fig


def plot_roc_curve(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    label: str = "Model",
) -> plt.Figure:
    """ROC curve with AUC annotation.

    Parameters
    ----------
    y_true   : np.ndarray  — binary true labels.
    y_scores : np.ndarray  — continuous anomaly scores or class probabilities.
    label    : str         — legend label for the curve.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc     = sklearn_auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, lw=1.8, color="#3b82d4",
            label=f"{label}  (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5, label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, lw=0.35, alpha=0.5)
    fig.tight_layout()
    return fig
