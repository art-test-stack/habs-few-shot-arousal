"""Train REVE to predict arousal directly or refine out-of-fold video predictions."""

import numpy as np
from arousal_baseline import RECORDING, collect_trials, read_trial_signals, trial_features
from fewshot_arousal import _eda_dynamics


def load_eeg_trials(root, encoder, *, eeg_only=False, allow_empty=False, day=1):
    for path in root.glob("PREPROCESSED/P*/*_task-emotion-video_multimodal.bdf"):
        match = RECORDING.fullmatch(path.name)
        if match and int(match[2]) != day:
            raise ValueError(f"Stage only day-{day} emotion recordings for chronological calibration.")

    def extras(signals, rates):
        dynamics = _eda_dynamics(signals, rates)
        if dynamics is None:
            return None
        return (*dynamics, encoder.prepare_trial(signals, rates).astype(np.float32))

    def extract(reader, channels, rates, lengths, onset):
        if eeg_only:
            signals = read_trial_signals(reader, channels, rates, lengths, onset)
            return None if signals is None else (encoder.prepare_trial(signals, rates).astype(np.float32), onset)
        features = trial_features(reader, channels, rates, lengths, onset, extra_features=extras)
        return None if features is None else (*features, onset)

    columns = ("normalized_eeg", "onset") if eeg_only else ("eda_dynamics", "normalized_eeg", "onset")
    trials, _ = collect_trials(root, np.random.default_rng(42), None, feature_extractor=extract,
                              extra_columns=columns, eeg_only=eeg_only)
    if trials.empty and not allow_empty:
        raise ValueError(f"No usable day-{day} trials in {root.name}.")
    return trials
