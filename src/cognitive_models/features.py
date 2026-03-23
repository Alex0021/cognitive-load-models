import logging
from typing import Any

import pandas as pd
import tqdm

from .pupil_utils import LHIPA, RIPA2, WaveletFeature

# Configure logging
logger = logging.getLogger(__name__)

FEATURE_SETS = {
    "colet": [r"pupil_diameter", r"saccades_", r"fixations_", r"blinks_"],
    "all": [
        r"pupil_.*wv",
        r"pupil_.*ipa",
        r"saccades_.*_(m|(std))",
        r"blinks_",
        r"fixations_.*_(m|(std))",
    ],
    "no_fixations": [r"pupil_.*wv", r"pupil_.*ipa", r"saccades_", r"blinks_"],
    "no_blinks": [r"pupil_.*wv", r"pupil_.*ipa", r"saccades_", r"fixations_"],
    "no_fix_no_blinks": [r"pupil_.*wv", r"pupil_.*ipa", r"saccades_"],
    "no_wavelets": [r"pupil_.*ipa", r"saccades_", r"fixations_"],
    "ipa_wavelets": [r"pupil_.*wv", r"pupil_.*ipa"],
    "pupil": [r"pupil_"],
}

_DEFAULT_FEATURES: dict[str, float] = {
    "fixations_count": 0.0,
    "fixations_frequency": 0.0,
    "fixations_duration_total": 0.0,
    "fixations_duration_mean": 0.0,
    "fixations_duration_median": 0.0,
    "fixations_duration_max": 0.0,
    "fixations_duration_std": 0.0,
    "fixations_duration_skew": 0.0,
    "fixations_duration_kurt": 0.0,
    "saccades_count": 0.0,
    "saccades_frequency": 0.0,
    "saccades_peak_velocity_min": 0.0,
    "saccades_peak_velocity_max": 0.0,
    "saccades_peak_velocity_skew": 0.0,
    "saccades_peak_velocity_kurt": 0.0,
    "saccades_amplitude_mean": 0.0,
    "saccades_amplitude_median": 0.0,
    "saccades_amplitude_max": 0.0,
    "saccades_amplitude_min": 0.0,
    "saccades_amplitude_std": 0.0,
    "saccades_amplitude_skew": 0.0,
    "saccades_amplitude_kurt": 0.0,
    "saccades_duration_mean": 0.0,
    "saccades_duration_median": 0.0,
    "saccades_duration_max": 0.0,
    "saccades_duration_std": 0.0,
    "saccades_duration_skew": 0.0,
    "saccades_duration_kurt": 0.0,
    "saccades_velocity_mean": 0.0,
    "saccades_velocity_std": 0.0,
    "saccades_velocity_skew": 0.0,
    "saccades_velocity_kurt": 0.0,
    "fixations_saccades_duration_ratio": 0.0,
    "blinks_count": 0.0,
    "blinks_frequency": 0.0,
    "blinks_duration_max": 0.0,
    "blinks_duration_min": 0.0,
    "blinks_duration_mean": 0.0,
    "pupil_diameter_mean": 0.0,
    "pupil_diameter_std": 0.0,
    "pupil_diameter_skewness": 0.0,
    "pupil_diameter_kurtosis": 0.0,
    "pupil_lhipa": 0.0,
    "pupil_ripa2": 0.0,
}


def extract_window_features(
    window_pupil_df: pd.DataFrame,
    fixations_df: pd.DataFrame,
    saccades_df: pd.DataFrame,
    gaps_df: pd.DataFrame,
) -> dict[str, Any]:
    """Extract features from the eye-tracking window data.

    Computes gaze-based features including fixations, saccades, and blinks statistics.

    :param window_pupil_df: DataFrame containing pupil data for the window.
    :param fixations_df: DataFrame containing fixations data for the window.
    :param saccades_df: DataFrame containing saccades data for the window.
    :param gaps_df: DataFrame containing gap information with columns 'start_timestamp',
                    'stop_timestamp', and 'is_blink'.
    :returns: Dictionary containing extracted features with keys matching _DEFAULT_FEATURES.
    """
    features = dict(_DEFAULT_FEATURES)  # Start with default values
    duration_sec = (
        window_pupil_df["timestamp_sec"].iloc[-1]
        - window_pupil_df["timestamp_sec"].iloc[0]
    )

    # 1- Fixations_df: count, duration mean/max/min/std
    features["fixations_count"] = len(fixations_df)
    features["fixations_frequency"] = len(fixations_df) / duration_sec
    features["fixations_duration_total"] = fixations_df["duration_ms"].sum()
    if not fixations_df.empty:
        features["fixations_duration_mean"] = fixations_df["duration_ms"].mean()
        features["fixations_duration_median"] = fixations_df["duration_ms"].median()
        features["fixations_duration_max"] = fixations_df["duration_ms"].max()
        features["fixations_duration_skew"] = fixations_df["duration_ms"].skew()
        features["fixations_duration_kurt"] = fixations_df["duration_ms"].kurtosis()
        features["fixations_duration_std"] = (
            fixations_df["duration_ms"].std() if len(fixations_df) > 1 else 0
        )

    # 2- Saccades_df: count, peak_velocity, amplitude mean/max/min/std, duration mean/max/min/std
    features["saccades_count"] = len(saccades_df)
    features["saccades_frequency"] = len(saccades_df) / duration_sec
    if not saccades_df.empty:
        features["saccades_peak_velocity_min"] = saccades_df["peak_velocity"].min()
        features["saccades_peak_velocity_max"] = saccades_df["peak_velocity"].max()
        features["saccades_peak_velocity_skew"] = saccades_df["peak_velocity"].skew()
        features["saccades_peak_velocity_kurt"] = saccades_df[
            "peak_velocity"
        ].kurtosis()
        features["saccades_amplitude_mean"] = saccades_df["amplitude"].mean()
        features["saccades_amplitude_median"] = saccades_df["amplitude"].median()
        features["saccades_amplitude_max"] = saccades_df["amplitude"].max()
        features["saccades_amplitude_min"] = saccades_df["amplitude"].min()
        features["saccades_amplitude_skew"] = saccades_df["amplitude"].skew()
        features["saccades_amplitude_kurt"] = saccades_df["amplitude"].kurtosis()
        features["saccades_amplitude_std"] = (
            saccades_df["amplitude"].std() if len(saccades_df) > 1 else 0
        )
        features["saccades_duration_mean"] = saccades_df["duration_ms"].mean()
        features["saccades_duration_median"] = saccades_df["duration_ms"].median()
        features["saccades_duration_max"] = saccades_df["duration_ms"].max()
        features["saccades_duration_skew"] = saccades_df["duration_ms"].skew()
        features["saccades_duration_kurt"] = saccades_df["duration_ms"].kurtosis()
        features["saccades_duration_std"] = (
            saccades_df["duration_ms"].std() if len(saccades_df) > 1 else 0
        )
        features["saccades_velocity_mean"] = saccades_df["velocity"].mean()
        features["saccades_velocity_skew"] = saccades_df["velocity"].skew()
        features["saccades_velocity_kurt"] = saccades_df["velocity"].kurtosis()
        features["saccades_velocity_std"] = (
            saccades_df["velocity"].std() if len(saccades_df) > 1 else 0
        )

    saccades_duration_total = saccades_df["duration_ms"].sum()
    features["fixations_saccades_duration_ratio"] = (
        features["fixations_duration_total"] / saccades_duration_total
        if saccades_duration_total > 0
        else 0
    )

    # 4- Blinks: count, duration mean
    blink_df = gaps_df[gaps_df["is_blink"]]
    features["blinks_frequency"] = len(blink_df) / duration_sec
    if not blink_df.empty:
        features["blinks_count"] = len(blink_df)
        features["blinks_duration_max"] = blink_df["duration_ms"].max()
        features["blinks_duration_min"] = blink_df["duration_ms"].min()
        features["blinks_duration_mean"] = blink_df["duration_ms"].mean()

    # 5- Basic pupil diameter features
    features["pupil_diameter_mean"] = window_pupil_df["pupil_diameter"].mean()
    features["pupil_diameter_std"] = window_pupil_df["pupil_diameter"].std()
    features["pupil_diameter_skewness"] = window_pupil_df["pupil_diameter"].skew()
    features["pupil_diameter_kurtosis"] = window_pupil_df["pupil_diameter"].kurtosis()

    return features


def extract_sliding_window_features(
    eye_data_grouped,
    preprocess_fn,
    gaze_calculation_fn,
    sample_rate: float = 60.0,
    window_size_samples: int = 600,
    window_step_samples: int = 600,
    rolling_buffer_sizes: int = 600,
    skip_edge_samples: int = 100,
    min_samples_per_window: int = 100,
    confidence_threshold: float = 30.0,
    wavelet_level: int = 4,
    margins_sec: float = 0.2,
    verbose: bool = True,
) -> pd.DataFrame:
    """Extract features using sliding windows from grouped eye-tracking data.

    Processes eye-tracking data organized by subject/task groups, applies preprocessing,
    calculates gaze-based features, and extracts windowed frequency-domain and gaze-based
    features using LHIPA, RIPA2, and wavelet decomposition.

    :param eye_data_grouped: GroupBy object from pandas with eye-tracking data grouped by subject/task.
                             For COLET: grouped by ['subject_id', 'task_id'].
                             For NBack: grouped by ['subject_id', 'task_id', 'trial_id'].
    :param preprocess_fn: Function to preprocess raw eye data
                         (e.g., cwpre.preprocess_colet_data or cwpre.preprocess_nback_data).
    :param gaze_calculation_fn: Function to calculate fixations/saccades
                               (e.g., cwgaze.calculate_fixations_saccades_idt).
    :param sample_rate: Sampling rate in Hz. Default: 60.0 (typical eye tracker rate).
    :param window_size_samples: Size of each analysis window in samples.
                               Default: 600 (10 seconds at 60 Hz).
    :param window_step_samples: Stride between windows in samples.
                               Default: 600 (no overlap between consecutive windows).
    :param rolling_buffer_sizes: length of the samples buffer used for the realtime pupil metrics
    :param skip_edge_samples: Number of samples to skip from start and end of each task
                             to avoid edge effects. Default: 100 samples (~1.67s at 60 Hz).
    :param min_samples_per_window: Minimum number of valid samples required per window.
                                  Windows with fewer samples are skipped. Default: 100.
    :param confidence_threshold: Maximum allowed data loss percentage to process a task.
                                Tasks exceeding this threshold are skipped. Default: 30.0%.
    :param wavelet_level: Decomposition level for wavelet features. Default: 4.
    :param margins_sec: Temporal margin for preprocessing in seconds. Default: 0.2.
    :param verbose: Enable detailed logging with warnings and debug messages.
                   When False, only TQDM progress bar is displayed. Default: True.
    :returns: Features DataFrame with columns for each extracted feature plus metadata columns.
             Columns include:
             - Gaze features: fixations_count, saccades_count, etc.
             - Frequency features: pupil_lhipa, pupil_ripa2, pupil_wv_coeff_*
             - Metadata: subject_id, task_id, [trial_id]
             - Target variables: any additional columns from processed data (e.g., mean_score, nback_level)
    :raises Exception: If preprocessing or gaze calculation fails on a task
                      (logged as warning, task skipped).
    """
    if not verbose:
        logger.disabled = True

    # Initialize statistics tracking
    stats = {
        "total_tasks": 0,
        "skipped_tasks_low_confidence": [],
        "total_windows": 0,
        "skipped_windows_low_samples": 0,
    }

    features_df = pd.DataFrame()

    # Initialize real-time feature extractors
    ripa2_rt = RIPA2(
        buffer_size=rolling_buffer_sizes,
        smoothing_window_s=window_size_samples / sample_rate,
        sample_rate=sample_rate,
    )
    wv_feature_rt = WaveletFeature(
        level=wavelet_level,
        buffer_size=rolling_buffer_sizes,
        sample_rate=sample_rate,
    )
    lhipa_rt = LHIPA(buffer_size=rolling_buffer_sizes, sample_rate=sample_rate)

    # Iterate through groups
    pbar = tqdm.tqdm(
        eye_data_grouped,
        desc="Extracting features",
        disable=False,
        ncols=80,
    )

    for group_id, group_df in pbar:
        stats["total_tasks"] += 1

        # Remove edge samples
        group_df = (
            group_df.iloc[skip_edge_samples:-skip_edge_samples]
            .sort_values("timestamp_sec")
            .reset_index(drop=True)
        )

        if len(group_df) == 0:
            if verbose:
                logger.warning(f"Task {group_id}: No data after removing edge samples")
            stats["skipped_tasks_low_confidence"].append(group_id)
            continue

        # Preprocess data
        try:
            processed_df, gaze_df, pupil_df, gaps_df = preprocess_fn(
                group_df, margins=margins_sec, verbose=False
            )
        except Exception as e:
            if verbose:
                logger.error(f"Task {group_id}: Preprocessing failed: {e}")
            stats["skipped_tasks_low_confidence"].append(group_id)
            continue

        # Check confidence threshold
        confidence_pct = processed_df["low_confidence_percentage"].iloc[0]
        if confidence_pct > confidence_threshold:
            if verbose:
                logger.warning(
                    f"Task {group_id}: Skipped due to low confidence ({confidence_pct:.2f}%)"
                )
            stats["skipped_tasks_low_confidence"].append(group_id)
            continue

        # Calculate gaze features
        try:
            fixations_df, saccades_df = gaze_calculation_fn(
                gaze_df,
                gaps_df,
                idt_duration_threshold=100,
                idt_dispersion_threshold=0.05,
                verbose=False,
            )
        except Exception as e:
            if verbose:
                logger.error(f"Task {group_id}: Gaze calculation failed: {e}")
            stats["skipped_tasks_low_confidence"].append(group_id)
            continue

        w_size = window_size_samples
        if window_size_samples < 0:
            w_size = len(group_df)  # Single window for entire task
            window_step_samples = w_size  # No stepping, just one window
            ripa2_rt.set_new_buffer_size(len(group_df))
            wv_feature_rt.set_new_buffer_size(len(group_df))
            lhipa_rt.set_new_buffer_size(len(group_df))
        # Warm start buffers with initial samples
        if len(pupil_df) > 0:
            warm_start_values = pupil_df.iloc[:skip_edge_samples][
                "pupil_diameter"
            ].values
            if len(warm_start_values) > 0:
                ripa2_rt.push_batch(warm_start_values.astype("float32"))
                wv_feature_rt.push_batch(warm_start_values.astype("float32"))
                lhipa_rt.push_batch(warm_start_values.astype("float32"))

        # Extract features per window
        feature_rows = []
        for t in range(0, len(group_df) - w_size + 1, window_step_samples):
            window_start_ts = t / sample_rate
            window_end_ts = (t + w_size) / sample_rate

            # Extract pupil data for window
            window_pupil_df = pupil_df[
                (pupil_df["timestamp_sec"] >= window_start_ts)
                & (pupil_df["timestamp_sec"] < window_end_ts)
            ].copy()

            # Check minimum samples requirement
            if len(window_pupil_df) < min_samples_per_window:
                if verbose:
                    logger.debug(
                        f"Task {group_id}, Window [{window_start_ts:.2f}, {window_end_ts:.2f}]: "
                        f"Skipped - only {len(window_pupil_df)} samples (need {min_samples_per_window})"
                    )
                stats["skipped_windows_low_samples"] += 1
                continue

            # Extract window-based gaze features
            window_gaps_df = gaps_df[
                (gaps_df["start_timestamp"] >= window_start_ts)
                & (gaps_df["start_timestamp"] < window_end_ts)
            ].copy()

            features_dict = extract_window_features(
                window_pupil_df,
                fixations_df[
                    (fixations_df["start_timestamp"] >= window_start_ts)
                    & (fixations_df["start_timestamp"] < window_end_ts)
                ],
                saccades_df[
                    (saccades_df["start_timestamp"] >= window_start_ts)
                    & (saccades_df["start_timestamp"] < window_end_ts)
                ],
                window_gaps_df,
            )

            # Extract frequency-domain features
            pupil_dia_values = window_pupil_df["pupil_diameter"].values
            if len(pupil_dia_values) > 0:
                ripa2_rt.push_batch(pupil_dia_values.astype("float32"))
                wv_feature_rt.push_batch(pupil_dia_values.astype("float32"))
                lhipa_rt.push_batch(pupil_dia_values.astype("float32"))

                features_dict["pupil_lhipa"] = lhipa_rt.current_lhipa()
                features_dict["pupil_ripa2"] = ripa2_rt.current_ripa2_smooth()

                # Add wavelet coefficients
                wv_coeffs = wv_feature_rt.get_last_smoothed_coefficients(
                    smoothing_size=w_size
                )
                for i, coeff in enumerate(wv_coeffs):
                    features_dict[f"pupil_wv_coeff_{i + 1}"] = coeff

            # Add metadata
            if isinstance(group_id, tuple):
                # Multiple grouping levels (subject_id, task_id, trial_id, etc.)
                for idx, col_name in enumerate(
                    ["subject_id", "task_id", "trial_id"][: len(group_id)]
                ):
                    features_dict[col_name] = group_id[idx]
            else:
                features_dict["subject_id"] = group_id

            # Add target variables if available in processed data
            for col in ["mean_score", "nback_level"]:
                if col in processed_df.columns:
                    features_dict[col] = processed_df[col].iloc[0]

            feature_rows.append(features_dict)

            stats["total_windows"] += 1

        # Clean up buffers after task
        ripa2_rt.flush()
        wv_feature_rt.flush()
        lhipa_rt.flush()

        # Append to main dataframe
        if feature_rows:
            features_df = pd.concat(
                [features_df, pd.DataFrame(feature_rows)], ignore_index=True
            )

    pbar.close()

    # Print summary statistics
    print("\n" + "=" * 70)
    print("FEATURE EXTRACTION SUMMARY")
    print("=" * 70)
    print("Window Configuration:")
    print(
        f"  - Size: {window_size_samples} samples ({window_size_samples / sample_rate:.2f}s)"
    )
    print(
        f"  - Stride: {window_step_samples} samples ({window_step_samples / sample_rate:.2f}s)"
    )
    print(
        f"  - Edge margin: {skip_edge_samples} samples ({skip_edge_samples / sample_rate:.2f}s)"
    )
    print("\nProcessing Results:")
    print(
        f"  - Tasks processed: {stats['total_tasks'] - len(stats['skipped_tasks_low_confidence'])}/{stats['total_tasks']}"
    )
    print(
        f"  - Tasks skipped (confidence < {confidence_threshold}%): {len(stats['skipped_tasks_low_confidence'])}"
    )
    print(f"  - Windows extracted: {stats['total_windows']}")
    print(
        f"  - Windows skipped (< {min_samples_per_window} samples): {stats['skipped_windows_low_samples']}"
    )
    print("\nOutput:")
    print(f"  - Total feature rows: {len(features_df)}")
    if len(features_df) > 0:
        print(f"  - Features per row: {len(features_df.columns)}")
        print(
            f"  - Missing values: {features_df.isna().sum().sum()} ({100 * features_df.isna().sum().sum() / (len(features_df) * len(features_df.columns)):.2f}%)"
        )
    print("=" * 70 + "\n")

    return features_df
