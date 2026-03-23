"""
Unit tests for pupil frequency features (LHIPA, RIPA2, WaveletFeature).
Tests validate correctness of frequency band extraction and feature computation.
"""

import numpy as np
import pytest
from cognitive_models.pupil_utils import LHIPA, RIPA2, WaveletFeature


class TestLHIPA:
    """Unit tests for LHIPA (Low-High Index of Pupillary Activity)."""

    @pytest.fixture
    def sample_rate(self):
        """Standard eye tracker sample rate."""
        return 60.0

    @pytest.fixture
    def buffer_size(self):
        """Standard window size for 5 seconds at 60Hz."""
        return 600

    def create_sinusoidal_signal(
        self, duration_sec: float, frequency_hz: float, sample_rate: float
    ) -> np.ndarray:
        """Create a pure sinusoidal signal at a specific frequency."""
        n_samples = int(duration_sec * sample_rate)
        t = np.arange(n_samples) / sample_rate
        return np.sin(2 * np.pi * frequency_hz * t)

    def test_lhipa_ratio_behavior(self, sample_rate, buffer_size):
        """Test that LHIPA correctly reflects the ratio of low/high frequency amplitudes.

        LHIPA should be higher when low frequencies dominate (higher amplitude)
        and lower when high frequencies dominate.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Pure high frequency (22 Hz) - high frequencies dominate
        high_freq_signal = np.sin(2 * np.pi * 22.0 * t)
        high_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        high_lhipa_rt.push_batch(high_freq_signal.astype(np.float32))
        high_lhipa = high_lhipa_rt.current_lhipa()

        # Pure low frequency (5 Hz) - low frequencies dominate
        low_freq_signal = np.sin(2 * np.pi * 5.0 * t)
        low_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        low_lhipa_rt.push_batch(low_freq_signal.astype(np.float32))
        low_lhipa = low_lhipa_rt.current_lhipa()

        # Both should be valid
        assert isinstance(high_lhipa, float) and not np.isnan(high_lhipa)
        assert isinstance(low_lhipa, float) and not np.isnan(low_lhipa)
        assert high_lhipa >= 0 and low_lhipa >= 0

        # LHIPA should be higher when low frequencies dominate
        assert low_lhipa > high_lhipa, (
            f"Low-frequency signal should have higher LHIPA ({low_lhipa}) "
            f"than high-frequency signal ({high_lhipa})"
        )

    def test_lhipa_with_varying_amplitudes(self, sample_rate, buffer_size):
        """Test LHIPA with different amplitude ratios between low and high frequencies.

        Higher amplitude in low frequencies should result in higher LHIPA.
        Uses asymmetrical ratios (5:1) to avoid symmetry effects from thresholding.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Low frequency with much higher amplitude (5:1 ratio)
        signal_low_dominant = 5.0 * np.sin(2 * np.pi * 5.0 * t) + 1.0 * np.sin(
            2 * np.pi * 22.0 * t
        )
        low_dominant_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        low_dominant_lhipa_rt.push_batch(signal_low_dominant.astype(np.float32))
        low_dominant_lhipa = low_dominant_lhipa_rt.current_lhipa()

        # High frequency with much higher amplitude (1:5 ratio)
        signal_high_dominant = 1.0 * np.sin(2 * np.pi * 5.0 * t) + 5.0 * np.sin(
            2 * np.pi * 22.0 * t
        )
        high_dominant_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        high_dominant_lhipa_rt.push_batch(signal_high_dominant.astype(np.float32))
        high_dominant_lhipa = high_dominant_lhipa_rt.current_lhipa()

        # Both should be valid
        assert isinstance(low_dominant_lhipa, float) and not np.isnan(
            low_dominant_lhipa
        )
        assert isinstance(high_dominant_lhipa, float) and not np.isnan(
            high_dominant_lhipa
        )

        # LHIPA should be higher when low frequencies have higher amplitude
        # Using 5:1 ratio to avoid symmetry effects from universal thresholding
        assert low_dominant_lhipa > high_dominant_lhipa, (
            f"Low-dominant signal should have higher LHIPA ({low_dominant_lhipa}) "
            f"than high-dominant signal ({high_dominant_lhipa})"
        )

    def test_lhipa_dc_baseline_vs_oscillations(self, sample_rate, buffer_size):
        """Test LHIPA distinguishes between constant baseline and oscillations.

        Pure DC (no oscillations) should have minimal low-to-high frequency ratio,
        while oscillating signals should have higher LHIPA values.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Pure DC with no oscillations
        dc_signal = np.ones(int(duration_sec * sample_rate)) * 3.5
        dc_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        dc_lhipa_rt.push_batch(dc_signal.astype(np.float32))
        dc_lhipa = dc_lhipa_rt.current_lhipa()

        # Signal with low-frequency oscillations
        oscillating_signal = 3.5 + np.sin(2 * np.pi * 5.0 * t)
        osc_lhipa_rt = LHIPA(sample_rate=sample_rate, buffer_size=buffer_size)
        osc_lhipa_rt.push_batch(oscillating_signal.astype(np.float32))
        osc_lhipa = osc_lhipa_rt.current_lhipa()

        # Both should be valid
        assert isinstance(dc_lhipa, float) and not np.isnan(dc_lhipa)
        assert isinstance(osc_lhipa, float) and not np.isnan(osc_lhipa)

        # Oscillating signal should have higher LHIPA than pure DC
        assert osc_lhipa > dc_lhipa, (
            f"Oscillating signal should have higher LHIPA ({osc_lhipa}) "
            f"than pure DC ({dc_lhipa})"
        )


class TestRIPA2:
    """Unit tests for RIPA2 (Real-time Index of Pupillary Activity 2)."""

    @pytest.fixture
    def sample_rate(self):
        return 60.0

    @pytest.fixture
    def buffer_size(self):
        return 300

    def test_ripa2_lf_dominant_vs_vlf_dominant(self, sample_rate, buffer_size):
        """Test RIPA2 with different frequency band dominance.

        RIPA2 = LF² - VLF²
        Should be higher when LF (0.29-4 Hz) dominates over VLF (<0.3 Hz).
        Uses small amplitudes to avoid clipping at RIPA2_MAX=1.5.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # LF-dominant signal: strong 1 Hz (in LF band) + weak 0.1 Hz (VLF)
        # Reduced amplitudes: 0.5 and 0.1 (5:1 ratio) to avoid clipping
        signal_lf_dominant = 0.5 * np.sin(2 * np.pi * 1.0 * t) + 0.1 * np.sin(
            2 * np.pi * 0.1 * t
        )
        lf_dominant_ripa2 = RIPA2(sample_rate=sample_rate, buffer_size=buffer_size)
        lf_dominant_ripa2.push_batch(signal_lf_dominant.astype(np.float32))
        lf_result = lf_dominant_ripa2.current_ripa2()

        # VLF-dominant signal: weak 1 Hz (LF) + strong 0.1 Hz (VLF)
        # Reduced amplitudes: 0.1 and 0.5 (1:5 ratio) to avoid clipping
        signal_vlf_dominant = 0.1 * np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.sin(
            2 * np.pi * 0.1 * t
        )
        vlf_dominant_ripa2 = RIPA2(sample_rate=sample_rate, buffer_size=buffer_size)
        vlf_dominant_ripa2.push_batch(signal_vlf_dominant.astype(np.float32))
        vlf_result = vlf_dominant_ripa2.current_ripa2()

        # Both should be valid
        assert lf_result is not None, "LF-dominant signal should produce valid RIPA2"
        assert vlf_result is not None, "VLF-dominant signal should produce valid RIPA2"

        # RIPA2 should be higher when LF band dominates over VLF
        assert lf_result > vlf_result, (
            f"LF-dominant signal should have higher RIPA2 ({lf_result}) "
            f"than VLF-dominant signal ({vlf_result})"
        )

    def test_ripa2_pure_lf_vs_constant(self, sample_rate, buffer_size):
        """Test RIPA2 distinguishes oscillations in LF band from constant baseline.

        LF band oscillations should produce higher RIPA2 than pure DC.
        Uses small amplitude (0.3) to avoid clipping at RIPA2_MAX=1.5.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Pure DC with no oscillations
        dc_signal = np.ones(int(duration_sec * sample_rate)) * 3.5
        dc_ripa2 = RIPA2(sample_rate=sample_rate, buffer_size=buffer_size)
        dc_ripa2.push_batch(dc_signal.astype(np.float32))
        dc_result = dc_ripa2.current_ripa2()

        # Signal with LF band oscillations (1 Hz in LF range)
        # Small amplitude (0.3) to avoid clipping
        lf_signal = 3.5 + 0.3 * np.sin(2 * np.pi * 1.0 * t)
        lf_ripa2 = RIPA2(sample_rate=sample_rate, buffer_size=buffer_size)
        lf_ripa2.push_batch(lf_signal.astype(np.float32))
        lf_result = lf_ripa2.current_ripa2()

        # Both should be valid
        assert dc_result is not None, "DC signal should produce valid RIPA2"
        assert lf_result is not None, "LF oscillations should produce valid RIPA2"

        # LF oscillations should produce higher RIPA2 than constant DC
        assert lf_result > dc_result, (
            f"LF oscillations should have higher RIPA2 ({lf_result}) "
            f"than pure DC ({dc_result})"
        )


class TestWaveletFeature:
    """Unit tests for WaveletFeature (real-time wavelet decomposition)."""

    @pytest.fixture
    def sample_rate(self):
        return 60.0

    @pytest.fixture
    def buffer_size(self):
        return 600

    @pytest.fixture
    def level(self):
        return 4

    def test_wavelet_high_frequency_dominance(self, sample_rate, buffer_size, level):
        """Test that high-frequency signals produce larger coefficients at finer levels.

        In wavelet decomposition, cD_1 (index=level, finest) captures highest frequencies,
        while cA_n (index=0, coarsest) captures lowest frequencies.
        pywt.wavedec returns: [cA_n, cD_n, cD_n-1, ..., cD_1]
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # High frequency signal (20 Hz)
        high_freq_signal = np.sin(2 * np.pi * 20.0 * t).astype(np.float32)
        wv_high = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_high.push_batch(high_freq_signal)
        coeffs_high = wv_high.get_last_smoothed_coefficients(smoothing_size=10)

        # Low frequency signal (2 Hz)
        low_freq_signal = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)
        wv_low = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_low.push_batch(low_freq_signal)
        coeffs_low = wv_low.get_last_smoothed_coefficients(smoothing_size=10)

        # Index=level (finest/cD_1) should be larger for high-frequency signal
        finest_idx = level
        assert coeffs_high[finest_idx] is not None and not np.isnan(
            coeffs_high[finest_idx]
        )
        assert coeffs_low[finest_idx] is not None and not np.isnan(
            coeffs_low[finest_idx]
        )
        assert coeffs_high[finest_idx] > coeffs_low[finest_idx], (
            f"Index {finest_idx} (finest/cD_1): High-freq signal should have larger coefficients ({coeffs_high[finest_idx]}) than low-freq ({coeffs_low[finest_idx]})"
        )

    def test_wavelet_low_frequency_dominance(self, sample_rate, buffer_size, level):
        """Test that low-frequency signals produce larger coefficients at coarser levels.

        Index 0 (cA_n, coarsest, approximation) captures the lowest frequencies.
        pywt.wavedec returns: [cA_n, cD_n, cD_n-1, ..., cD_1]
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # High frequency signal (20 Hz)
        high_freq_signal = np.sin(2 * np.pi * 20.0 * t).astype(np.float32)
        wv_high = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_high.push_batch(high_freq_signal)
        coeffs_high = wv_high.get_last_smoothed_coefficients(smoothing_size=10)

        # Low frequency signal (2 Hz)
        low_freq_signal = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)
        wv_low = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_low.push_batch(low_freq_signal)
        coeffs_low = wv_low.get_last_smoothed_coefficients(smoothing_size=10)

        # Index 0 (coarsest/cA_n) should be larger for low-frequency signal
        coarsest_idx = 0  # Approximation coefficients (cA) are at index 0
        assert coeffs_high[coarsest_idx] is not None and not np.isnan(
            coeffs_high[coarsest_idx]
        )
        assert coeffs_low[coarsest_idx] is not None and not np.isnan(
            coeffs_low[coarsest_idx]
        )
        assert coeffs_low[coarsest_idx] > coeffs_high[coarsest_idx], (
            f"Index {coarsest_idx} (coarsest/cA): Low-freq signal should have larger coefficients ({coeffs_low[coarsest_idx]}) than high-freq ({coeffs_high[coarsest_idx]})"
        )

    def test_wavelet_mixed_frequencies_coefficient_distribution(
        self, sample_rate, buffer_size, level
    ):
        """Test that mixed-frequency signals show distributed coefficients across levels.

        A signal with both low and high frequencies should activate multiple levels.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Mixed signal: 5 Hz (low) + 0.5 × 15 Hz (high) for 10:1 energy ratio
        mixed_signal = (
            5.0 * np.sin(2 * np.pi * 5.0 * t) + 0.5 * np.sin(2 * np.pi * 15.0 * t)
        ).astype(np.float32)
        wv_mixed = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_mixed.push_batch(mixed_signal)
        coeffs_mixed = wv_mixed.get_last_smoothed_coefficients(smoothing_size=10)

        # Pure low frequency (5 Hz) for comparison
        low_only_signal = np.sin(2 * np.pi * 5.0 * t).astype(np.float32)
        wv_low = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_low.push_batch(low_only_signal)
        coeffs_low = wv_low.get_last_smoothed_coefficients(smoothing_size=10)

        # Coarse levels (index=0) should be similar (both have 5 Hz)
        coarsest_idx = 0
        assert (
            coeffs_mixed[coarsest_idx] is not None
            and coeffs_low[coarsest_idx] is not None
        )
        # Mixed should have slightly larger coarse coefficients due to higher amplitude
        assert coeffs_mixed[coarsest_idx] > 0.9 * coeffs_low[coarsest_idx], (
            "Coarse level (index=0): Mixed signal should have comparable or larger coefficients"
        )

        # Finer levels (index=level) should show energy from high-frequency component
        fine_idx = level
        assert coeffs_mixed[fine_idx] is not None and coeffs_low[fine_idx] is not None
        # Mixed signal should have more energy in fine levels due to 15 Hz component
        assert coeffs_mixed[fine_idx] > coeffs_low[fine_idx], (
            f"Fine level (index={fine_idx}): Mixed signal should have larger coefficients ({coeffs_mixed[fine_idx]}) due to high-frequency component ({coeffs_low[fine_idx]})"
        )

    def test_wavelet_dc_vs_oscillation(self, sample_rate, buffer_size, level):
        """Test that pure DC (baseline) has negligible high-frequency coefficients.

        DC signal should have energy only in the coarsest (approximation) level.
        """
        duration_sec = buffer_size / sample_rate
        t = np.arange(int(duration_sec * sample_rate)) / sample_rate

        # Pure DC (constant baseline)
        dc_signal = np.ones(int(duration_sec * sample_rate)) * 3.5
        wv_dc = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_dc.push_batch(dc_signal.astype(np.float32))
        coeffs_dc = wv_dc.get_last_smoothed_coefficients(smoothing_size=10)

        # DC + oscillation
        osc_signal = 3.5 + np.sin(2 * np.pi * 8.0 * t)
        wv_osc = WaveletFeature(
            buffer_size=buffer_size, sample_rate=sample_rate, level=level
        )
        wv_osc.push_batch(osc_signal.astype(np.float32))
        coeffs_osc = wv_osc.get_last_smoothed_coefficients(smoothing_size=10)

        # Coarse level (index=0) should be similar (both have DC baseline)
        coarsest_idx = 0
        assert (
            coeffs_dc[coarsest_idx] is not None and coeffs_osc[coarsest_idx] is not None
        )
        # Oscillating signal will have slightly larger or similar coarse coeff (due to higher amplitude)
        assert coeffs_osc[coarsest_idx] >= 0.8 * coeffs_dc[coarsest_idx], (
            "Coarsest level (index=0) should be comparable for DC vs DC+oscillation"
        )

        # Fine levels (index=level) should differ significantly
        fine_idx = level
        assert coeffs_dc[fine_idx] is not None and coeffs_osc[fine_idx] is not None
        # Oscillating signal should have much larger fine-level coefficients
        assert coeffs_osc[fine_idx] > 2.0 * coeffs_dc[fine_idx], (
            f"Fine level (index={fine_idx}): Oscillating signal should have much larger coefficients ({coeffs_osc[fine_idx]}) than pure DC ({coeffs_dc[fine_idx]})"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
