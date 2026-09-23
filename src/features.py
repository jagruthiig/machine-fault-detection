"""
src/features.py
===============
Time-domain and frequency-domain feature extraction from vibration windows.

Responsibilities
----------------
- Compute 10 time-domain statistical features per window.
- Compute the FFT of each window and derive 10 frequency-domain features.
- Calculate physics-based Bearing Defect Frequencies (BPFO, BPFI, BSF) from
  known CWRU bearing geometry parameters.
- Assemble all features into a pandas DataFrame ready for model training.

Educational notes — Time-Domain Features
-----------------------------------------
RMS:              Overall vibration energy.  Rises with fault severity.
Peak:             Maximum instantaneous shock amplitude.
Peak-to-Peak:     Full waveform swing — sensitive to impulsive events.
Crest Factor:     Peak / RMS.  Impulsive faults raise this ratio dramatically.
Kurtosis:         4th statistical moment.  Healthy ≈ 3 (Gaussian noise);
                  faulty bearings produce sharp impulses pushing it to 10–30.
                  This is the single most diagnostic time-domain feature.
Skewness:         Asymmetry of the amplitude distribution.
Variance:         Energy dispersion around the mean.
Shape Factor:     RMS / mean(|x|).  Captures waveform shape.
Impulse Factor:   Peak / mean(|x|).  Alternative impulsiveness measure.
Clearance Factor: Peak / (mean(sqrt(|x|)))^2.  Sensitive to early faults.

Educational notes — Frequency-Domain Features
----------------------------------------------
Spectral Centroid:  Amplitude-weighted average frequency.  Shifts upward
                    when high-frequency fault harmonics appear.
Spectral Variance:  Energy spread around the centroid.
Spectral Kurtosis:  Detects narrow high-energy spikes from bearing harmonics.
Spectral Entropy:   Shannon entropy of the normalised spectrum.  Healthy
                    signals are more uniform (higher entropy); faults
                    concentrate energy at specific frequencies (lower entropy).
Band Energy Ratio:  Energy near a known fault frequency / total energy.
BPFO Amplitude:     FFT magnitude at the Ball-Pass Frequency Outer-race.
BPFI Amplitude:     FFT magnitude at the Ball-Pass Frequency Inner-race.
BSF  Amplitude:     FFT magnitude at the Ball Spin Frequency.
Peak Frequency:     Frequency of the dominant FFT peak (Hz).
Top-5 Peak Energy:  Sum of magnitudes at the 5 largest spectral peaks.

Bearing Defect Frequency Formulas  (CWRU 6205-2RS JEM SKF bearing)
-------------------------------------------------------------------
  n  (number of balls) = 9
  d  (ball diameter)   = 0.3126 in
  D  (pitch diameter)  = 1.537  in
  θ  (contact angle)   = 0°  →  cos θ = 1

  shaft_freq = RPM / 60                              (Hz)
  BPFO = (n/2) * shaft_freq * (1 − d/D)   ≈ 3.585 × shaft_freq
  BPFI = (n/2) * shaft_freq * (1 + d/D)   ≈ 5.415 × shaft_freq
  BSF  = (D/(2d)) * shaft_freq * (1 − (d/D)²) ≈ 2.357 × shaft_freq
"""

import math

import numpy as np
import pandas as pd

from src.preprocessing import apply_hann_window

# ---------------------------------------------------------------------------
# CWRU bearing geometry constants (SKF 6205-2RS JEM)
# ---------------------------------------------------------------------------

CWRU_N_BALLS       = 9
CWRU_BALL_DIA_IN   = 0.3126   # inches
CWRU_PITCH_DIA_IN  = 1.537    # inches
CWRU_CONTACT_ANGLE = 0.0      # degrees  (cos 0° = 1)

# ---------------------------------------------------------------------------
# Band-energy window half-width (Hz) around each BDF
# ---------------------------------------------------------------------------
_BDF_BAND_HZ = 20.0           # ± 20 Hz around each bearing defect frequency

# ---------------------------------------------------------------------------
# Feature column name lists
# ---------------------------------------------------------------------------

TIME_FEATURE_NAMES = [
    "rms",
    "peak",
    "peak_to_peak",
    "crest_factor",
    "kurtosis",
    "skewness",
    "variance",
    "shape_factor",
    "impulse_factor",
    "clearance_factor",
]

FREQ_FEATURE_NAMES = [
    "spectral_centroid",
    "spectral_variance",
    "spectral_kurtosis",
    "spectral_entropy",
    "band_energy_ratio",
    "bpfo_amplitude",
    "bpfi_amplitude",
    "bsf_amplitude",
    "peak_frequency",
    "top5_peak_energy_sum",
]

ALL_FEATURE_NAMES = TIME_FEATURE_NAMES + FREQ_FEATURE_NAMES


# ---------------------------------------------------------------------------
# Bearing Defect Frequencies
# ---------------------------------------------------------------------------

def compute_bearing_defect_frequencies(rpm: float) -> dict:
    """Calculate BPFO, BPFI, and BSF for the CWRU test bearing.

    Uses the SKF 6205-2RS JEM bearing geometry with a simplified zero
    contact angle (cos θ = 1).

    Parameters
    ----------
    rpm : float
        Shaft speed in revolutions per minute.

    Returns
    -------
    dict
        Keys: ``'bpfo_hz'``, ``'bpfi_hz'``, ``'bsf_hz'``.

    Examples
    --------
    >>> bdf = compute_bearing_defect_frequencies(1750)
    >>> round(bdf['bpfo_hz'], 1)
    104.6
    """
    shaft_hz = rpm / 60.0
    n = CWRU_N_BALLS
    d = CWRU_BALL_DIA_IN
    D = CWRU_PITCH_DIA_IN
    cos_theta = math.cos(math.radians(CWRU_CONTACT_ANGLE))

    bpfo_hz = (n / 2.0) * shaft_hz * (1.0 - (d / D) * cos_theta)
    bpfi_hz = (n / 2.0) * shaft_hz * (1.0 + (d / D) * cos_theta)
    bsf_hz  = (D / (2.0 * d)) * shaft_hz * (1.0 - ((d / D) * cos_theta) ** 2)

    return {"bpfo_hz": bpfo_hz, "bpfi_hz": bpfi_hz, "bsf_hz": bsf_hz}


# ---------------------------------------------------------------------------
# Time-domain features
# ---------------------------------------------------------------------------

def compute_time_features(windows: np.ndarray) -> pd.DataFrame:
    """Compute 10 time-domain statistical features for each window.

    Parameters
    ----------
    windows : np.ndarray
        2-D array of shape ``(n_windows, window_size)``.
        Windows must already be DC-corrected (zero mean per row).
        Do NOT pass Hann-tapered windows here — the taper distorts
        time-domain statistics.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_windows, 10)``, columns = ``TIME_FEATURE_NAMES``.
    """
    x = windows.astype(np.float64)          # (N, W)
    N, W = x.shape

    # ── RMS ──────────────────────────────────────────────────────────────────
    # sqrt( mean(x²) )
    rms = np.sqrt(np.mean(x ** 2, axis=1))

    # ── Peak ─────────────────────────────────────────────────────────────────
    # max absolute amplitude in the window
    peak = np.max(np.abs(x), axis=1)

    # ── Peak-to-Peak ──────────────────────────────────────────────────────────
    peak_to_peak = np.max(x, axis=1) - np.min(x, axis=1)

    # ── Crest Factor ──────────────────────────────────────────────────────────
    # Peak / RMS  — impulsive faults push this well above √2 ≈ 1.414
    crest_factor = np.where(rms > 0, peak / rms, 0.0)

    # ── Kurtosis ──────────────────────────────────────────────────────────────
    # 4th standardised moment.  Pure Gaussian noise → 3.0  (Fisher=False / non-excess).
    # Impulsive bearing faults push it to 10–30.
    # Formula: E[(x - μ)^4] / σ^4   (non-excess / Pearson kurtosis)
    mu    = x.mean(axis=1, keepdims=True)
    sigma = x.std(axis=1, keepdims=True)
    # Guard against zero-variance windows (e.g. all-constant)
    safe_sigma = np.where(sigma > 0, sigma, 1.0)
    kurtosis = np.mean(((x - mu) / safe_sigma) ** 4, axis=1)

    # ── Skewness ──────────────────────────────────────────────────────────────
    # 3rd standardised moment — asymmetry of the amplitude distribution
    skewness = np.mean(((x - mu) / safe_sigma) ** 3, axis=1)

    # ── Variance ─────────────────────────────────────────────────────────────
    variance = np.var(x, axis=1)

    # ── Shape Factor ──────────────────────────────────────────────────────────
    # RMS / mean(|x|)  — captures waveform shape independent of amplitude
    mean_abs = np.mean(np.abs(x), axis=1)
    safe_mean_abs = np.where(mean_abs > 0, mean_abs, 1.0)
    shape_factor = rms / safe_mean_abs

    # ── Impulse Factor ────────────────────────────────────────────────────────
    # Peak / mean(|x|)  — complementary impulsiveness metric
    impulse_factor = peak / safe_mean_abs

    # ── Clearance Factor ──────────────────────────────────────────────────────
    # Peak / (mean(sqrt(|x|)))²  — sensitive to early-stage faults
    mean_sqrt_abs = np.mean(np.sqrt(np.abs(x)), axis=1)
    safe_msqa = np.where(mean_sqrt_abs > 0, mean_sqrt_abs, 1.0)
    clearance_factor = peak / (safe_msqa ** 2)

    data = {
        "rms":              rms,
        "peak":             peak,
        "peak_to_peak":     peak_to_peak,
        "crest_factor":     crest_factor,
        "kurtosis":         kurtosis,
        "skewness":         skewness,
        "variance":         variance,
        "shape_factor":     shape_factor,
        "impulse_factor":   impulse_factor,
        "clearance_factor": clearance_factor,
    }
    return pd.DataFrame(data, columns=TIME_FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Frequency-domain features
# ---------------------------------------------------------------------------

def compute_frequency_features(
    windows: np.ndarray,
    fs: int = 12_000,
    rpm: float = 1750.0,
) -> pd.DataFrame:
    """Compute 10 FFT-based frequency-domain features for each window.

    Internally applies a Hann taper before the FFT.  The caller should pass
    DC-corrected windows (output of :func:`preprocessing.remove_dc_offset`).

    Parameters
    ----------
    windows : np.ndarray
        2-D array of shape ``(n_windows, window_size)``.  DC-corrected.
    fs : int
        Sampling frequency in Hz.
    rpm : float
        Shaft speed used to compute Bearing Defect Frequencies.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_windows, 10)``, columns = ``FREQ_FEATURE_NAMES``.
    """
    # ── Apply Hann taper before FFT ───────────────────────────────────────────
    tapered = apply_hann_window(windows.astype(np.float64))   # (N, W)
    N, W = tapered.shape

    # ── FFT — single-sided magnitude spectrum ─────────────────────────────────
    # rfft gives only the non-redundant half of the spectrum (0 … fs/2)
    spectrum = np.fft.rfft(tapered, axis=1)            # complex (N, W//2+1)
    mag      = np.abs(spectrum)                         # magnitudes (N, W//2+1)
    freqs    = np.fft.rfftfreq(W, d=1.0 / fs)          # frequency axis (Hz)

    n_bins = mag.shape[1]

    # Normalise to get a probability distribution for entropy / centroid
    mag_sum = mag.sum(axis=1, keepdims=True)
    # Avoid division by zero for silent windows
    safe_sum = np.where(mag_sum > 0, mag_sum, 1.0)
    mag_norm = mag / safe_sum                           # (N, n_bins) sums to 1

    # ── Spectral Centroid ─────────────────────────────────────────────────────
    # Amplitude-weighted average frequency
    spectral_centroid = (mag_norm * freqs).sum(axis=1)

    # ── Spectral Variance ─────────────────────────────────────────────────────
    # Weighted variance of frequency around the centroid
    centroid_2d = spectral_centroid[:, np.newaxis]      # (N, 1) for broadcasting
    spectral_variance = (mag_norm * (freqs - centroid_2d) ** 2).sum(axis=1)

    # ── Spectral Kurtosis ─────────────────────────────────────────────────────
    # 4th moment of the normalised spectrum — detects narrow impulsive peaks
    std_spec = np.sqrt(spectral_variance)
    safe_std = np.where(std_spec > 0, std_spec, 1.0)[:, np.newaxis]
    spectral_kurtosis = (mag_norm * ((freqs - centroid_2d) / safe_std) ** 4).sum(axis=1)

    # ── Spectral Entropy ──────────────────────────────────────────────────────
    # Shannon entropy of the normalised magnitude spectrum.
    # A uniform (healthy) spectrum has maximum entropy;
    # a spectrum with sharp fault peaks has lower entropy.
    eps = 1e-12
    spectral_entropy = -(mag_norm * np.log(mag_norm + eps)).sum(axis=1)

    # ── Bearing Defect Frequencies ────────────────────────────────────────────
    bdf = compute_bearing_defect_frequencies(rpm)
    bpfo_hz = bdf["bpfo_hz"]
    bpfi_hz = bdf["bpfi_hz"]
    bsf_hz  = bdf["bsf_hz"]

    # Helper: find the FFT bin magnitude closest to a target frequency
    def _bin_magnitude(target_hz: float) -> np.ndarray:
        """Return the FFT magnitude at the bin nearest to *target_hz*."""
        idx = np.argmin(np.abs(freqs - target_hz))
        return mag[:, idx]

    # Helper: sum of magnitude in a ±band_hz window around a target frequency
    def _band_energy(target_hz: float, band_hz: float = _BDF_BAND_HZ) -> np.ndarray:
        mask = (freqs >= target_hz - band_hz) & (freqs <= target_hz + band_hz)
        if mask.sum() == 0:
            mask[np.argmin(np.abs(freqs - target_hz))] = True
        return mag[:, mask].sum(axis=1)

    bpfo_amplitude = _bin_magnitude(bpfo_hz)
    bpfi_amplitude = _bin_magnitude(bpfi_hz)
    bsf_amplitude  = _bin_magnitude(bsf_hz)

    # ── Band Energy Ratio ─────────────────────────────────────────────────────
    # Energy near the most prominent BDF (BPFO used as primary target)
    # divided by total spectral energy.  Rises sharply for matching fault type.
    band_energy = _band_energy(bpfo_hz)
    total_energy = mag.sum(axis=1)
    band_energy_ratio = np.where(
        total_energy > 0, band_energy / total_energy, 0.0
    )

    # ── Peak Frequency ────────────────────────────────────────────────────────
    # Frequency of the single bin with the largest magnitude
    peak_frequency = freqs[np.argmax(mag, axis=1)]

    # ── Top-5 Peak Energy Sum ─────────────────────────────────────────────────
    # Sum of the 5 largest magnitude values — captures harmonic structure
    # without needing to know exact frequencies in advance.
    if n_bins >= 5:
        top5 = np.partition(mag, -5, axis=1)[:, -5:]
    else:
        top5 = mag
    top5_peak_energy_sum = top5.sum(axis=1)

    data = {
        "spectral_centroid":     spectral_centroid,
        "spectral_variance":     spectral_variance,
        "spectral_kurtosis":     spectral_kurtosis,
        "spectral_entropy":      spectral_entropy,
        "band_energy_ratio":     band_energy_ratio,
        "bpfo_amplitude":        bpfo_amplitude,
        "bpfi_amplitude":        bpfi_amplitude,
        "bsf_amplitude":         bsf_amplitude,
        "peak_frequency":        peak_frequency,
        "top5_peak_energy_sum":  top5_peak_energy_sum,
    }
    return pd.DataFrame(data, columns=FREQ_FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------

def extract_all_features(
    windows: np.ndarray,
    fs: int = 12_000,
    rpm: float = 1750.0,
) -> pd.DataFrame:
    """Compute and concatenate all 20 time + frequency features.

    Parameters
    ----------
    windows : np.ndarray
        2-D array of shape ``(n_windows, window_size)``.
        Should be DC-corrected (zero mean per row).
        The Hann taper is applied internally, only for the FFT path.
    fs : int
        Sampling frequency in Hz.
    rpm : float
        Shaft speed in RPM for Bearing Defect Frequency calculation.

    Returns
    -------
    pd.DataFrame
        Shape ``(n_windows, 20)``, columns = ``ALL_FEATURE_NAMES``.
    """
    df_time = compute_time_features(windows)
    df_freq = compute_frequency_features(windows, fs=fs, rpm=rpm)
    return pd.concat([df_time, df_freq], axis=1)
