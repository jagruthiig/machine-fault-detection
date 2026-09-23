"""
tests/test_features.py
======================
Unit tests for src/features.py  and pure-logic functions in src/data_loader.py.

Covers:
  - parse_filename  (no .mat files required)
  - segment_signal  (pure NumPy)
  - compute_bearing_defect_frequencies  (physics formulas)
  - compute_time_features  (against analytically known signals)
  - compute_frequency_features  (against pure sine waves)
  - extract_all_features  (shape contract)
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from src.data_loader import parse_filename, segment_signal
from src.features import (
    compute_bearing_defect_frequencies,
    compute_time_features,
    compute_frequency_features,
    extract_all_features,
    TIME_FEATURE_NAMES,
    FREQ_FEATURE_NAMES,
    ALL_FEATURE_NAMES,
    CWRU_N_BALLS, CWRU_BALL_DIA_IN, CWRU_PITCH_DIA_IN,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sine_windows():
    """10 windows of a 1 kHz pure sine at 12 kHz, amplitude=1."""
    fs = 12_000
    t  = np.arange(1024) / fs
    w  = np.sin(2 * np.pi * 1_000 * t)
    return np.tile(w, (10, 1))   # (10, 1024)


@pytest.fixture
def gaussian_windows():
    """50 windows of zero-mean Gaussian noise."""
    rng = np.random.default_rng(seed=99)
    return rng.standard_normal((50, 1024))


@pytest.fixture
def constant_windows():
    """5 windows where every sample = 2.0 (after DC removal → all zeros)."""
    return np.ones((5, 1024)) * 2.0


# ============================================================================
# parse_filename  (data_loader)
# ============================================================================

class TestParseFilename:
    def test_normal_load0(self):
        m = parse_filename("Normal_0.mat")
        assert m["label"]             == "Normal"
        assert m["fault_type"]        == "Normal"
        assert m["fault_severity_in"] is None
        assert m["load_hp"]           == 0

    def test_inner_race_007_load2(self):
        m = parse_filename("IR007_2.mat")
        assert m["label"]             == "Inner Race"
        assert m["fault_type"]        == "IR"
        assert abs(m["fault_severity_in"] - 0.007) < 1e-9
        assert m["load_hp"]           == 2

    def test_outer_race_at_position(self):
        m = parse_filename("OR007@6_1.mat")
        assert m["label"]      == "Outer Race"
        assert m["fault_type"] == "OR"
        assert m["load_hp"]    == 1

    def test_ball_fault_021(self):
        m = parse_filename("B021_3.mat")
        assert m["label"]             == "Ball"
        assert abs(m["fault_severity_in"] - 0.021) < 1e-9
        assert m["load_hp"]           == 3

    def test_no_extension_works(self):
        m = parse_filename("IR014_0")
        assert m["fault_type"] == "IR"
        assert abs(m["fault_severity_in"] - 0.014) < 1e-9

    def test_invalid_filename_raises(self):
        with pytest.raises(ValueError, match="Cannot parse"):
            parse_filename("some_random_file.mat")


# ============================================================================
# segment_signal  (data_loader)
# ============================================================================

class TestSegmentSignal:
    def test_output_shape_no_overlap(self):
        signal  = np.arange(10240, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.0)
        assert windows.shape == (10, 1024)

    def test_output_shape_50pct_overlap(self):
        signal  = np.arange(10240, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.5)
        assert windows.shape == (19, 1024)

    def test_first_window_content(self):
        signal  = np.arange(2048, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.0)
        np.testing.assert_array_equal(windows[0], signal[:1024])

    def test_second_window_no_overlap(self):
        signal  = np.arange(2048, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.0)
        np.testing.assert_array_equal(windows[1], signal[1024:2048])

    def test_second_window_50pct_overlap(self):
        signal  = np.arange(2048, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.5)
        np.testing.assert_array_equal(windows[1], signal[512:1536])

    def test_invalid_overlap_raises(self):
        signal = np.arange(1024, dtype=float)
        with pytest.raises(ValueError, match="overlap"):
            segment_signal(signal, window_size=512, overlap=1.0)

    def test_output_is_writable_copy(self):
        signal  = np.arange(2048, dtype=float)
        windows = segment_signal(signal, window_size=1024, overlap=0.0)
        windows[0, 0] = 9999.0   # must not raise


# ============================================================================
# compute_bearing_defect_frequencies
# ============================================================================

class TestBDF:
    def test_returns_three_keys(self):
        bdf = compute_bearing_defect_frequencies(1750)
        assert set(bdf.keys()) == {"bpfo_hz", "bpfi_hz", "bsf_hz"}

    def test_all_positive(self):
        bdf = compute_bearing_defect_frequencies(1750)
        assert bdf["bpfo_hz"] > 0
        assert bdf["bpfi_hz"] > 0
        assert bdf["bsf_hz"]  > 0

    def test_bpfi_greater_than_bpfo(self):
        """BPFI > BPFO because inner-race passes more balls per revolution."""
        bdf = compute_bearing_defect_frequencies(1750)
        assert bdf["bpfi_hz"] > bdf["bpfo_hz"]

    def test_scales_linearly_with_rpm(self):
        """Doubling RPM should exactly double all BDFs."""
        bdf1 = compute_bearing_defect_frequencies(1000)
        bdf2 = compute_bearing_defect_frequencies(2000)
        np.testing.assert_allclose(bdf2["bpfo_hz"], 2 * bdf1["bpfo_hz"], rtol=1e-9)
        np.testing.assert_allclose(bdf2["bpfi_hz"], 2 * bdf1["bpfi_hz"], rtol=1e-9)
        np.testing.assert_allclose(bdf2["bsf_hz"],  2 * bdf1["bsf_hz"],  rtol=1e-9)

    def test_bpfo_multiplier_approx_3_585(self):
        """BPFO = (n/2) * (1 - d/D) * shaft_freq → multiplier ≈ 3.585."""
        bdf = compute_bearing_defect_frequencies(1800)
        shaft_hz = 1800 / 60
        mult = bdf["bpfo_hz"] / shaft_hz
        expected = (CWRU_N_BALLS / 2) * (1 - CWRU_BALL_DIA_IN / CWRU_PITCH_DIA_IN)
        assert abs(mult - expected) < 0.001

    def test_bpfi_multiplier_approx_5_415(self):
        bdf = compute_bearing_defect_frequencies(1800)
        shaft_hz = 1800 / 60
        mult = bdf["bpfi_hz"] / shaft_hz
        expected = (CWRU_N_BALLS / 2) * (1 + CWRU_BALL_DIA_IN / CWRU_PITCH_DIA_IN)
        assert abs(mult - expected) < 0.001


# ============================================================================
# compute_time_features
# ============================================================================

class TestTimeFeatures:
    def test_output_shape(self, gaussian_windows):
        df = compute_time_features(gaussian_windows)
        assert df.shape == (50, 10)

    def test_output_columns(self, gaussian_windows):
        df = compute_time_features(gaussian_windows)
        assert list(df.columns) == TIME_FEATURE_NAMES

    def test_rms_pure_sine(self, sine_windows):
        """RMS of a full-cycle unit-amplitude sine = 1 / sqrt(2)."""
        df = compute_time_features(sine_windows)
        expected = 1.0 / np.sqrt(2)
        np.testing.assert_allclose(df["rms"].values, expected, rtol=1e-3)

    def test_peak_pure_sine(self, sine_windows):
        """Peak of a unit-amplitude sine = 1.0."""
        df = compute_time_features(sine_windows)
        np.testing.assert_allclose(df["peak"].values, 1.0, rtol=1e-4)

    def test_crest_factor_sine(self, sine_windows):
        """Crest factor of a pure sine = peak / RMS = sqrt(2) ≈ 1.4142."""
        df = compute_time_features(sine_windows)
        np.testing.assert_allclose(df["crest_factor"].values, np.sqrt(2), rtol=1e-3)

    def test_kurtosis_gaussian_near_3(self, gaussian_windows):
        """Kurtosis of Gaussian noise → 3 (Pearson / non-excess)."""
        df = compute_time_features(gaussian_windows)
        # Allow generous tolerance — kurtosis of finite samples varies
        assert abs(df["kurtosis"].mean() - 3.0) < 0.5, \
            f"Expected kurtosis ≈ 3, got {df['kurtosis'].mean():.3f}"

    def test_skewness_symmetric_near_zero(self, gaussian_windows):
        """Skewness of a symmetric distribution should be near 0."""
        df = compute_time_features(gaussian_windows)
        assert abs(df["skewness"].mean()) < 0.3

    def test_variance_matches_numpy(self, gaussian_windows):
        df = compute_time_features(gaussian_windows)
        expected = np.var(gaussian_windows, axis=1)
        np.testing.assert_allclose(df["variance"].values, expected, rtol=1e-9)

    def test_peak_to_peak_positive(self, gaussian_windows):
        df = compute_time_features(gaussian_windows)
        assert (df["peak_to_peak"] > 0).all()

    def test_no_nan_values(self, gaussian_windows):
        df = compute_time_features(gaussian_windows)
        assert not df.isnull().any().any(), "No NaN values expected in time features"

    def test_constant_window_shape_factor_is_one(self):
        """For a constant signal (all same value), shape_factor = RMS / mean(|x|) = 1."""
        wins = np.ones((3, 1024)) * 5.0
        df   = compute_time_features(wins)
        np.testing.assert_allclose(df["shape_factor"].values, 1.0, rtol=1e-9)


# ============================================================================
# compute_frequency_features
# ============================================================================

class TestFrequencyFeatures:
    def test_output_shape(self, gaussian_windows):
        df = compute_frequency_features(gaussian_windows, fs=12_000)
        assert df.shape == (50, 10)

    def test_output_columns(self, gaussian_windows):
        df = compute_frequency_features(gaussian_windows, fs=12_000)
        assert list(df.columns) == FREQ_FEATURE_NAMES

    def test_peak_frequency_near_sine_freq(self):
        """For a pure 1 kHz sine, the peak frequency should be close to 1000 Hz."""
        fs  = 12_000
        t   = np.arange(1024) / fs
        win = np.sin(2 * np.pi * 1_000 * t)
        wins = win[np.newaxis, :]    # (1, 1024)
        df   = compute_frequency_features(wins, fs=fs)
        peak_freq = df["peak_frequency"].iloc[0]
        assert abs(peak_freq - 1_000) < 50, \
            f"Expected peak near 1000 Hz, got {peak_freq:.1f} Hz"

    def test_spectral_entropy_positive(self, gaussian_windows):
        df = compute_frequency_features(gaussian_windows)
        assert (df["spectral_entropy"] > 0).all()

    def test_band_energy_ratio_in_unit_interval(self, gaussian_windows):
        df = compute_frequency_features(gaussian_windows)
        assert (df["band_energy_ratio"] >= 0).all()
        assert (df["band_energy_ratio"] <= 1).all()

    def test_no_nan_values(self, gaussian_windows):
        df = compute_frequency_features(gaussian_windows)
        assert not df.isnull().any().any()


# ============================================================================
# extract_all_features
# ============================================================================

class TestExtractAllFeatures:
    def test_output_shape(self, gaussian_windows):
        df = extract_all_features(gaussian_windows, fs=12_000, rpm=1750)
        assert df.shape == (50, 20)

    def test_output_columns(self, gaussian_windows):
        df = extract_all_features(gaussian_windows, fs=12_000, rpm=1750)
        assert list(df.columns) == ALL_FEATURE_NAMES

    def test_first_10_cols_are_time_features(self, gaussian_windows):
        df = extract_all_features(gaussian_windows)
        assert list(df.columns[:10]) == TIME_FEATURE_NAMES

    def test_last_10_cols_are_freq_features(self, gaussian_windows):
        df = extract_all_features(gaussian_windows)
        assert list(df.columns[10:]) == FREQ_FEATURE_NAMES

    def test_no_nan_values(self, gaussian_windows):
        df = extract_all_features(gaussian_windows)
        assert not df.isnull().any().any()
