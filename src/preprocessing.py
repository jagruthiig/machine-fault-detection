"""
src/preprocessing.py
=====================
Signal and feature preprocessing for vibration data.

Responsibilities
----------------
- Remove DC offset from raw accelerometer windows.
- Apply a Hann window function before FFT to suppress spectral leakage.
- (Optional) Apply a zero-phase Butterworth bandpass filter to isolate
  bearing-fault frequency bands.
- Fit a StandardScaler on the training feature matrix and transform all splits.

Educational notes
-----------------
DC offset:
    Accelerometers occasionally output a non-zero mean due to a gravity
    component or sensor bias.  Subtracting the window mean centres the
    signal around zero before any statistical feature is computed.

Hann window:
    When you compute the FFT of a finite-length signal segment, the abrupt
    start and end of the window act like a rectangular multiplication.  This
    causes energy to "leak" from true frequency peaks into neighbouring bins
    (spectral leakage).  Multiplying each window by a smooth Hann taper
    reduces this effect dramatically at the cost of slightly lower frequency
    resolution.  For an educational comparison, plot the FFT of the same
    window with and without the taper — you will clearly see the difference.

    IMPORTANT: Apply the Hann taper ONLY to windows going into the FFT.
    Do NOT apply it before computing time-domain features (RMS, kurtosis …)
    — the taper would distort those statistics.

StandardScaler:
    CRITICAL — fit the scaler ONLY on training windows, then apply the same
    fitted scaler to validation and test sets.  Fitting on all data leaks
    test-set statistics into the model and inflates reported performance.
"""

import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Default sampling frequency in Hz for CWRU 12 kHz files.
SAMPLING_FREQ_HZ = 12_000

#: Butterworth filter order — 4th order gives good roll-off without ringing.
FILTER_ORDER = 4


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def remove_dc_offset(windows: np.ndarray) -> np.ndarray:
    """Subtract the per-window mean to remove the DC component.

    Parameters
    ----------
    windows : np.ndarray
        2-D array of shape ``(n_windows, window_size)``.

    Returns
    -------
    np.ndarray
        DC-corrected array with the same shape.  Each row has zero mean.

    Notes
    -----
    Broadcasting: ``windows - windows.mean(axis=1, keepdims=True)``
    subtracts each row's own mean, leaving row means exactly zero.
    """
    return windows - windows.mean(axis=1, keepdims=True)


def apply_hann_window(windows: np.ndarray) -> np.ndarray:
    """Multiply each window by a Hann taper to reduce spectral leakage.

    Parameters
    ----------
    windows : np.ndarray
        2-D array of shape ``(n_windows, window_size)``.

    Returns
    -------
    np.ndarray
        Hann-tapered array with the same shape.

    Notes
    -----
    The Hann (raised-cosine) taper:
        w[n] = 0.5 * (1 − cos(2π n / (N−1)))
    starts and ends at 0, peaks at 1 in the centre.

    Only apply this before FFT computation.  Do NOT use it for
    time-domain feature extraction.
    """
    n = windows.shape[1]
    hann = np.hanning(n)           # shape (n,)
    return windows * hann          # broadcasts over all rows


def bandpass_filter(
    signal: np.ndarray,
    fs: int = SAMPLING_FREQ_HZ,
    low_hz: float = 1_000.0,
    high_hz: float = 6_000.0,
    order: int = FILTER_ORDER,
) -> np.ndarray:
    """Apply a zero-phase Butterworth bandpass filter to a 1-D signal.

    Parameters
    ----------
    signal : np.ndarray
        1-D acceleration signal.
    fs : int
        Sampling frequency in Hz.
    low_hz : float
        Lower cutoff frequency in Hz.
    high_hz : float
        Upper cutoff frequency in Hz (must be < fs / 2).
    order : int
        Filter order.  Higher = steeper roll-off but more ringing risk.

    Returns
    -------
    np.ndarray
        Filtered signal with the same length as the input.

    Notes
    -----
    Uses second-order sections (``sosfilt``) rather than ``b, a``
    coefficients — SOS form is numerically stable for high-order filters.
    ``sosfilt`` applies the filter in the forward direction only; for
    zero-phase (no time-shift) filtering use ``sosfiltfilt`` instead.
    Educational use: call this once on the full raw signal, then re-segment
    the filtered signal and compare FFT spectra to the unfiltered version.
    """
    nyquist = fs / 2.0
    if high_hz >= nyquist:
        raise ValueError(
            f"high_hz ({high_hz} Hz) must be less than the Nyquist "
            f"frequency ({nyquist} Hz)."
        )
    sos = butter(order, [low_hz / nyquist, high_hz / nyquist],
                 btype="bandpass", output="sos")
    return sosfilt(sos, signal)


def fit_scaler(X_train: np.ndarray) -> StandardScaler:
    """Fit a StandardScaler on the training feature matrix.

    Parameters
    ----------
    X_train : np.ndarray or pd.DataFrame
        Feature matrix of shape ``(n_samples, n_features)``.
        Must contain ONLY training-split samples.

    Returns
    -------
    sklearn.preprocessing.StandardScaler
        Fitted scaler.  Store this object and reuse it for all
        subsequent transforms — do NOT refit on val or test data.
    """
    scaler = StandardScaler()
    scaler.fit(X_train)
    return scaler


def scale_features(scaler: StandardScaler, X: np.ndarray) -> np.ndarray:
    """Apply a previously fitted scaler to a feature matrix.

    Parameters
    ----------
    scaler : sklearn.preprocessing.StandardScaler
        Scaler returned by :func:`fit_scaler`.
    X : np.ndarray or pd.DataFrame
        Feature matrix to transform.  Must have the same number of
        columns as the matrix used to fit the scaler.

    Returns
    -------
    np.ndarray
        Scaled feature matrix with the same shape as ``X``.
    """
    return scaler.transform(X)
