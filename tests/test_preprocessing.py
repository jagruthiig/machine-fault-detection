"""
tests/test_preprocessing.py
============================
Unit tests for src/preprocessing.py.

Each test validates one preprocessing function against a known, analytically
simple input where the expected output can be computed by hand.
"""

import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
from src.preprocessing import (
    remove_dc_offset,
    apply_hann_window,
    bandpass_filter,
    fit_scaler,
    scale_features,
    SAMPLING_FREQ_HZ,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def windows_with_dc():
    """10 windows of Gaussian noise with a +2.5 DC offset."""
    rng = np.random.default_rng(seed=0)
    noise = rng.standard_normal((10, 1024))
    return noise + 2.5


@pytest.fixture
def zero_dc_windows():
    """10 windows of zero-mean Gaussian noise (no DC offset)."""
    rng = np.random.default_rng(seed=1)
    return rng.standard_normal((10, 1024))


@pytest.fixture
def constant_windows():
    """5 windows where every sample equals 1.0 — easy to verify manually."""
    return np.ones((5, 1024))


# ---------------------------------------------------------------------------
# remove_dc_offset
# ---------------------------------------------------------------------------

class TestRemoveDcOffset:
    def test_output_means_are_zero(self, windows_with_dc):
        corrected = remove_dc_offset(windows_with_dc)
        np.testing.assert_allclose(
            corrected.mean(axis=1), 0, atol=1e-10,
            err_msg="Each window mean should be exactly 0 after DC removal"
        )

    def test_shape_preserved(self, windows_with_dc):
        corrected = remove_dc_offset(windows_with_dc)
        assert corrected.shape == windows_with_dc.shape

    def test_already_zero_mean_stays_zero_mean(self, zero_dc_windows):
        """If input already has near-zero mean per row, output means stay near zero."""
        corrected = remove_dc_offset(zero_dc_windows)
        np.testing.assert_allclose(corrected.mean(axis=1), 0, atol=1e-10)

    def test_constant_window_becomes_zeros(self, constant_windows):
        """A constant-valued window (all 1.0) should become all zeros."""
        corrected = remove_dc_offset(constant_windows)
        np.testing.assert_allclose(corrected, 0, atol=1e-12)


# ---------------------------------------------------------------------------
# apply_hann_window
# ---------------------------------------------------------------------------

class TestApplyHannWindow:
    def test_shape_preserved(self, zero_dc_windows):
        tapered = apply_hann_window(zero_dc_windows)
        assert tapered.shape == zero_dc_windows.shape

    def test_first_sample_near_zero(self, constant_windows):
        """Hann taper starts at 0, so the first sample of any window → 0."""
        tapered = apply_hann_window(constant_windows)
        assert abs(tapered[0, 0]) < 0.01, \
            f"First sample should be ~0 after Hann taper, got {tapered[0, 0]:.4f}"

    def test_last_sample_near_zero(self, constant_windows):
        """Hann taper ends at 0, so the last sample → 0."""
        tapered = apply_hann_window(constant_windows)
        assert abs(tapered[0, -1]) < 0.01, \
            f"Last sample should be ~0 after Hann taper, got {tapered[0, -1]:.4f}"

    def test_centre_sample_near_one(self, constant_windows):
        """For a constant-1 input, the centre sample of the Hann taper ≈ 1."""
        tapered = apply_hann_window(constant_windows)
        centre  = constant_windows.shape[1] // 2
        assert abs(tapered[0, centre] - 1.0) < 0.01, \
            f"Centre sample should be ~1 for a constant input, got {tapered[0, centre]:.4f}"

    def test_reduces_energy_vs_rectangular(self, zero_dc_windows):
        """Hann taper always reduces total energy compared to the rectangular (no taper) window."""
        tapered   = apply_hann_window(zero_dc_windows)
        energy_rect = np.sum(zero_dc_windows ** 2)
        energy_hann = np.sum(tapered ** 2)
        assert energy_hann < energy_rect, \
            "Hann-tapered energy should be less than rectangular energy"


# ---------------------------------------------------------------------------
# bandpass_filter
# ---------------------------------------------------------------------------

class TestBandpassFilter:
    def test_output_length_matches_input(self):
        rng    = np.random.default_rng(seed=2)
        signal = rng.standard_normal(12_000)
        out    = bandpass_filter(signal, fs=SAMPLING_FREQ_HZ, low_hz=1_000, high_hz=5_000)
        assert len(out) == len(signal)

    def test_attenuates_dc(self):
        """A bandpass filter should attenuate the DC component (0 Hz)."""
        # Pure DC signal
        signal  = np.ones(12_000) * 3.0
        out     = bandpass_filter(signal, fs=SAMPLING_FREQ_HZ, low_hz=1000, high_hz=5000)
        # After filtering, the mean should be close to 0
        assert abs(out.mean()) < 0.1, \
            f"Bandpass filter should remove DC; mean is {out.mean():.4f}"

    def test_invalid_high_hz_raises(self):
        """high_hz >= Nyquist should raise ValueError."""
        signal = np.ones(1024)
        with pytest.raises(ValueError, match="Nyquist"):
            bandpass_filter(signal, fs=12_000, high_hz=6_000)   # exactly Nyquist


# ---------------------------------------------------------------------------
# fit_scaler / scale_features
# ---------------------------------------------------------------------------

class TestScaler:
    def test_fit_transform_zero_mean(self):
        rng     = np.random.default_rng(seed=3)
        X_train = rng.standard_normal((100, 20)) * 5 + 3
        scaler  = fit_scaler(X_train)
        X_scaled = scale_features(scaler, X_train)
        np.testing.assert_allclose(X_scaled.mean(axis=0), 0, atol=1e-10)

    def test_fit_transform_unit_variance(self):
        rng     = np.random.default_rng(seed=4)
        X_train = rng.standard_normal((100, 20)) * 5 + 3
        scaler  = fit_scaler(X_train)
        X_scaled = scale_features(scaler, X_train)
        np.testing.assert_allclose(X_scaled.std(axis=0), 1, atol=1e-10)

    def test_shape_preserved(self):
        rng     = np.random.default_rng(seed=5)
        X_train = rng.standard_normal((50, 10))
        scaler  = fit_scaler(X_train)
        X_scaled = scale_features(scaler, X_train)
        assert X_scaled.shape == X_train.shape

    def test_scaler_uses_train_statistics_on_test(self):
        """Applying the train-fitted scaler to test data should NOT give zero mean on test."""
        rng      = np.random.default_rng(seed=6)
        X_train  = rng.standard_normal((100, 5)) + 0.0   # mean ≈ 0
        X_test   = rng.standard_normal((30, 5))  + 10.0  # mean ≈ 10 (very different)
        scaler   = fit_scaler(X_train)
        X_test_s = scale_features(scaler, X_test)
        # The test set means should NOT be near 0 — they were shifted by 10
        assert np.any(np.abs(X_test_s.mean(axis=0)) > 1.0), \
            "Test-set means after train-scaler should NOT be zero when distributions differ"
