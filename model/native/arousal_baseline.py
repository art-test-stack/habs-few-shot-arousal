"""Predict reported arousal from HABS preprocessed emotion recordings on CPU."""

from collections import Counter
import numpy as np
import pandas as pd
from pyedflib import EdfReader
from scipy.signal import butter, find_peaks, sosfiltfilt, welch
from benchmark.recordings import VIDEO_RECORDING as RECORDING, conductance as uV_to_uS
EEG = ("F3", "F4", "C3", "C4", "P3", "P4")
BANDS = ((4, 8), (8, 13), (13, 30))
WINDOW_S = 9.5
LABEL_COLUMNS = ["participant_id", "day", "start_marker", "end_marker", "video", "rating_arousal"]


def load_labels(path):
    labels = pd.read_csv(path, usecols=LABEL_COLUMNS, dtype=str, na_values=["TESTSUBJECT"])
    labels["participant_id"] = labels["participant_id"].str.strip()
    labels["video"] = labels["video"].str.strip().str.casefold().replace("", pd.NA)
    day_pattern = r"(?i)^\s*(?:day[-_ ]*)?(\d+)(?:\.0+)?\s*$"
    labels["day"] = labels["day"].str.extract(day_pattern, expand=False)
    integers = ["day", "start_marker", "end_marker"]
    for column in integers + ["rating_arousal"]:
        labels[column] = pd.to_numeric(labels[column], errors="coerce")
    labels = labels.dropna(subset=LABEL_COLUMNS)
    labels = labels.loc[labels["rating_arousal"].between(1, 9)].copy()
    labels = labels.loc[labels[integers].mod(1).eq(0).all(axis=1)].copy()
    labels[integers] = labels[integers].astype(int)
    if labels.duplicated(["participant_id", "day", "start_marker"]).any():
        raise ValueError("Rated trials have duplicate participant/day/start-marker keys.")
    return labels


def annotation_by_code(reader):
    times, _, descriptions = reader.readAnnotations()
    by_code = {}
    for onset, description in zip(times, descriptions, strict=True):
        if description.strip().isdigit():
            by_code.setdefault(int(description), []).append(float(onset))
    return by_code


def read_trial_signals(reader, channels, rates, signal_lengths, onset):
    signals = {}
    for name, channel in channels.items():
        rate = rates[name]
        start = round(onset * rate)
        count = round(WINDOW_S * rate)
        if start < 0 or start + count > signal_lengths[channel]:
            return None
        signal = reader.readSignal(channel, start, count)
        if len(signal) != count or not np.isfinite(signal).all() or np.ptp(signal) == 0:
            return None
        signals[name] = signal
    return signals


def ecg_intervals(signal, rate):
    sos = butter(2, (5, 20), btype="bandpass", fs=rate, output="sos")
    width = max(1, round(0.08 * rate))
    envelope = np.convolve(np.abs(sosfiltfilt(sos, signal)), np.ones(width) / width, mode="same")
    peaks, _ = find_peaks(envelope, distance=round(0.4 * rate), prominence=np.std(envelope))
    durations = np.diff(peaks) / rate
    valid = (durations >= 0.4) & (durations <= 1.5)
    return (peaks[:-1] / rate + durations / 2)[valid], durations[valid]


def trial_features(reader, channels, rates, signal_lengths, onset, *, extra_features=None):
    signals = read_trial_signals(reader, channels, rates, signal_lengths, onset)
    if signals is None:
        return None
    eeg_features = []
    for name in EEG:
        freq, power = welch(signals[name], fs=rates[name], nperseg=round(2 * rates[name]))
        total = power[(freq >= BANDS[0][0]) & (freq < BANDS[-1][1])].sum()
        if total <= 0:
            return None
        eeg_features.extend(power[(freq >= low) & (freq < high)].sum() / total for low, high in BANDS)

    _, rr = ecg_intervals(signals["ECG"], rates["ECG"])
    if len(rr) < 4:
        return None

    gsr = uV_to_uS(signals["GSR"])
    if np.ptp(gsr) == 0 or np.mean(np.diff(gsr) == 0) > 0.5:
        return None
    third = len(gsr) // 3
    gsr_change = np.median(gsr[-third:]) - np.median(gsr[:third])
    gsr_low, gsr_high = np.quantile(gsr, [0.1, 0.9])
    baseline = eeg_features, [np.median(60 / rr), gsr_change, gsr_high - gsr_low]
    if extra_features is None:
        return baseline
    extra = extra_features(signals, rates)
    return None if extra is None else (*baseline, *extra)


def extract_trials(path, labels, counts, feature_extractor=None, *, eeg_only=False):
    if feature_extractor is None:
        if eeg_only:
            raise ValueError("Provide a feature extractor for EEG-only trials.")
        feature_extractor = trial_features
    with EdfReader(str(path)) as reader:
        available = reader.getSignalLabels()
        required = EEG if eeg_only else (*EEG, "ECG", "GSR")
        if any(available.count(name) != 1 for name in required):
            counts["missing_or_ambiguous_channel"] += len(labels)
            return
        channels = {name: available.index(name) for name in required}
        rates = {name: reader.getSampleFrequency(index) for name, index in channels.items()}
        if any(rate < (1 if name == "GSR" else 64) for name, rate in rates.items()):
            counts["unsupported_sample_rate"] += len(labels)
            return
        if not eeg_only:
            unit = reader.getPhysicalDimension(channels["GSR"]).strip().replace("µ", "u").replace("μ", "u")
            if unit != "uV":
                counts["unsupported_gsr_unit"] += len(labels)
                return
        annotations = annotation_by_code(reader)
        signal_lengths = reader.getNSamples()
        for label in labels.itertuples(index=False):
            starts = annotations.get(label.start_marker, [])
            ends = annotations.get(label.end_marker, [])
            if len(starts) != 1 or len(ends) != 1:
                counts["missing_or_ambiguous_marker"] += 1
            elif ends[0] - starts[0] < WINDOW_S:
                counts["short_or_invalid_video_interval"] += 1
            else:
                features = feature_extractor(reader, channels, rates, signal_lengths, starts[0])
                if features is None:
                    counts["unusable_signal"] += 1
                else:
                    counts["usable"] += 1
                    yield label.participant_id, label.video, label.rating_arousal, *features


def coverage(trials):
    return {
        "trials": len(trials),
        "participants": trials["participant"].nunique(),
        "clips": trials["clip"].nunique(),
    }


def collect_trials(data, rng, max_participants, *, feature_extractor=None, extra_columns=(), eeg_only=False):
    labels = load_labels(data / "labels_train.csv")
    groups = labels.groupby(["participant_id", "day"])
    recordings = []
    for path in sorted(data.glob("PREPROCESSED/P*/*_task-emotion-video_multimodal.bdf")):
        match = RECORDING.fullmatch(path.name)
        if match and match[1] == path.parent.name:
            key = (match[1], int(match[2]))
            if key in groups.groups:
                recordings.append((key, path))

    if max_participants is not None:
        available = sorted({key[0] for key, _ in recordings})
        selected = set(rng.choice(available, size=min(max_participants, len(available)), replace=False))
        recordings = [(key, path) for key, path in recordings if key[0] in selected]

    counts = Counter()
    rows = []
    for key, path in recordings:
        rated_trials = groups.get_group(key)
        counts["rated_trials_in_selected_recordings"] += len(rated_trials)
        rows.extend(extract_trials(path, rated_trials, counts, feature_extractor, eeg_only=eeg_only))

    feature_columns = extra_columns if eeg_only else ("eeg", "peripheral", *extra_columns)
    trials = pd.DataFrame(rows, columns=["participant", "clip", "arousal", *feature_columns])
    report = {
        "window_seconds": WINDOW_S,
        "max_participants": max_participants,
        "rated_trials_in_label_table": len(labels),
        "selected_recordings": len(recordings),
        "trial_extraction_counts": dict(counts),
        "usable": coverage(trials),
    }
    return trials, report
