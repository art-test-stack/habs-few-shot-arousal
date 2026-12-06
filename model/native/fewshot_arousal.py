"""Test a fixed three-label arousal calibration on later held-out clips."""

import numpy as np
from adaptive_lag_features import lag_bank_features
from arousal_baseline import EEG, RECORDING, collect_trials, trial_features
OFFSET_SHRINKAGE = 0.5
EXTRA_COLUMNS = ("eda_dynamics", "onset")


def _eda_dynamics(signals, rates):
    lag_features = lag_bank_features(signals, rates, EEG)
    return None if lag_features is None else lag_features[:1]


def _extract_trial(reader, channels, rates, signal_lengths, onset):
    features = trial_features(reader, channels, rates, signal_lengths, onset, extra_features=_eda_dynamics)
    return None if features is None else (*features, onset)


def load_trials(data):
    """Extract eligible trials and their segment-relative onsets from day 1."""
    for path in data.glob("PREPROCESSED/P*/*_task-emotion-video_multimodal.bdf"):
        match = RECORDING.fullmatch(path.name)
        if match and int(match[2]) != 1:
            raise ValueError("Stage only day-1 emotion recordings for chronological calibration.")
    return collect_trials(
        data, np.random.default_rng(42), None, feature_extractor=_extract_trial, extra_columns=EXTRA_COLUMNS,
    )
