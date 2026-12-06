"""Read the same eligible Day 1 trials as the archived HABS benchmark."""

from collections import defaultdict
from hashlib import file_digest, sha256
import json
import re

import numpy as np
import pandas as pd
from pyedflib import EdfReader
from scipy.signal import butter, find_peaks, sosfiltfilt, welch

DATASET = "HABSteam/multimodal-eeg-emotion"
REVISION = "3fea05994e17494a4da6b1d50ad7b7e8d4cdb096"
VIDEO_RECORDING = re.compile(r"(P\d+)_day-(\d+)_task-emotion-video_multimodal\.bdf")

EEG = ("F3", "F4", "C3", "C4", "P3", "P4")
CHANNELS = (*EEG, "ECG", "GSR")
BANDS = ((4, 8), (8, 13), (13, 30))
WINDOW = 9.5
FILE = re.compile(r"(P\d+)_day-1_task-emotion-video_multimodal\.bdf")
LABEL_COLUMNS = ["participant_id", "day", "start_marker", "end_marker", "video", "rating_arousal"]


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def ratings_digest(rows):
    return sha256(pd.util.hash_pandas_object(rows, index=False).to_numpy()).hexdigest()


def verify_day1_video_sources(provenance, data):
    audit = json.loads(provenance.read_text())
    if (audit["canonical_repo"], audit["revision"]) != (DATASET, REVISION):
        raise ValueError("Use the original video recordings from the approved mirror.")
    records = {row["path"]: row for row in audit["matched"]}
    seen = set()
    for root in data:
        for path in sorted(root.glob("PREPROCESSED/P*/*_task-emotion-video_multimodal.bdf")):
            match = VIDEO_RECORDING.fullmatch(path.name)
            if match is None or match[1] != path.parent.name or int(match[2]) != 1:
                raise ValueError("The original benchmark must use only matched Day 1 recordings.")
            relative = path.relative_to(root).as_posix()
            source = records[relative]
            if relative in seen or source["bytes"] != path.stat().st_size or source["sha256"] != checksum(path):
                raise ValueError(f"{relative} must match its unique verified official recording.")
            seen.add(relative)
    if seen != records.keys():
        raise ValueError("The archive must cover every original benchmark recording.")
    return checksum(provenance)


def checked_json(path, expected):
    contents = path.read_bytes()
    if sha256(contents).hexdigest() != expected:
        raise ValueError(f"{path} differs from the verified HABS archive.")
    return json.loads(contents)


def load_labels(path):
    labels = pd.read_csv(path, usecols=LABEL_COLUMNS, dtype=str, na_values=["TESTSUBJECT"])
    labels["participant_id"] = labels["participant_id"].str.strip()
    labels["video"] = labels["video"].str.strip().str.casefold().replace("", pd.NA)
    labels["day"] = labels["day"].str.extract(r"(?i)^\s*(?:day[-_ ]*)?(\d+)(?:\.0+)?\s*$", expand=False)
    keys = ["day", "start_marker", "end_marker"]
    for column in (*keys, "rating_arousal"):
        labels[column] = pd.to_numeric(labels[column], errors="coerce")
    labels = labels.dropna(subset=LABEL_COLUMNS)
    labels = labels.loc[labels["rating_arousal"].between(1, 9) & labels[keys].mod(1).eq(0).all(axis=1)]
    if labels.duplicated(["participant_id", "day", "start_marker"]).any():
        raise ValueError("Duplicate participant, day and start marker in ratings.")
    return labels.loc[labels["day"].eq(1)].groupby("participant_id")


def conductance(voltage):
    # HABS calibration table, with voltage in volts and resistance in kΩ.
    resistance = np.interp(voltage / 1e6, [-2.14, -1.99755, -1.59528, 0.0167, 1.70074, 2.00199],
                           [1000, 500, 250, 125, 50, 25])
    return 1000 / resistance


def ecg_intervals(signal, rate):
    bandpass = butter(2, (5, 20), btype="bandpass", fs=rate, output="sos")
    width = max(1, round(0.08 * rate))
    envelope = np.convolve(np.abs(sosfiltfilt(bandpass, signal)), np.ones(width) / width, mode="same")
    peaks, _ = find_peaks(envelope, distance=round(0.4 * rate), prominence=np.std(envelope))
    rr = np.diff(peaks) / rate
    valid = (rr >= 0.4) & (rr <= 1.5)
    return (peaks[:-1] / rate + rr / 2)[valid], rr[valid]


def current_ecg(path, onsets):
    """Rebuild the current-clip heart rate and log RMSSD used by the one-lead ECG model."""
    measurements = []
    with EdfReader(str(path)) as bdf:
        names = bdf.getSignalLabels()
        if names.count("ECG") != 1:
            raise ValueError(f"{path} requires one recorded ECG channel.")
        channel = names.index("ECG")
        rate = bdf.getSampleFrequency(channel)
        size = bdf.getNSamples()[channel]
        if rate <= 80:
            raise ValueError(f"{path} has an ECG sample rate below the detector's requirement.")
        for onset in onsets:
            first, last = np.ceil(np.asarray([onset, onset + WINDOW]) * rate - 1e-8).astype(int)
            if first < 0 or last > size:
                raise ValueError(f"{path} does not cover the expected ECG window.")
            signal = bdf.readSignal(channel, first, last - first)
            if len(signal) != last - first or not np.isfinite(signal).all() or np.ptp(signal) == 0:
                raise ValueError(f"{path} contains an invalid ECG window.")
            times, rr = ecg_intervals(signal, rate)
            adjacent = abs(np.diff(times) - .5 * (rr[:-1] + rr[1:])) <= 2. / rate
            squared = np.square(np.diff(rr)[adjacent])
            if len(rr) < 4 or rr.sum() < .60 * max(WINDOW, len(signal) / rate) or len(squared) < 3:
                raise ValueError(f"{path} contains too few valid ECG beat intervals.")
            rmssd = np.sqrt(squared.sum() / len(squared))
            measurements.append((60. / np.median(rr), np.log(max(.0001, rmssd))))
    return np.asarray(measurements, dtype=float).reshape(-1, 2)


def features(signals, rates):
    powers = []
    for name in EEG:
        freq, power = welch(signals[name], fs=rates[name], nperseg=round(2 * rates[name]))
        total = power[(freq >= 4) & (freq < 30)].sum()
        if total <= 0:
            return None
        powers.extend(power[(freq >= lo) & (freq < hi)].sum() / total for lo, hi in BANDS)
    _, rr = ecg_intervals(signals["ECG"], rates["ECG"])
    eda = conductance(signals["GSR"])
    if len(rr) < 4 or np.ptp(eda) == 0 or np.mean(np.diff(eda) == 0) > 0.5:
        return None
    third = len(eda) // 3
    low, high = np.quantile(eda, (0.1, 0.9))
    peripheral = [np.median(60 / rr), np.median(eda[-third:]) - np.median(eda[:third]), high - low]
    # The archive computes all eight overlapping EDA windows, then retains 0, 2, 4 and 6 s.
    rate = rates["GSR"]
    width = round(2 * rate)
    starts = [round(second * rate) for second in (0, 2, 4, 6)]
    if round(7 * rate) + width > len(eda):
        return None
    means = np.array([eda[start:start + width].mean() for start in starts])
    return np.r_[powers, peripheral, means - means.mean()]


def read_recording(path, labels):
    with EdfReader(str(path)) as bdf:
        names = bdf.getSignalLabels()
        if any(names.count(name) != 1 for name in CHANNELS):
            return
        channels = {name: names.index(name) for name in CHANNELS}
        rates = {name: bdf.getSampleFrequency(channel) for name, channel in channels.items()}
        unit = bdf.getPhysicalDimension(channels["GSR"]).strip().replace("µ", "u").replace("μ", "u")
        if unit != "uV" or any(rate < (1 if name == "GSR" else 64) for name, rate in rates.items()):
            return
        samples = bdf.getNSamples()
        markers = defaultdict(list)
        times, _, annotations = bdf.readAnnotations()
        for onset, annotation in zip(times, annotations, strict=True):
            if annotation.strip().isdigit():
                markers[int(annotation)].append(float(onset))
        for label in labels.itertuples(index=False):
            start, end = markers[label.start_marker], markers[label.end_marker]
            if len(start) != 1 or len(end) != 1 or end[0] - start[0] < WINDOW:
                continue
            signals = {}
            for name, channel in channels.items():
                sample = round(start[0] * rates[name])
                count = round(WINDOW * rates[name])
                if sample < 0 or sample + count > samples[channel]:
                    break
                values = bdf.readSignal(channel, sample, count)
                if len(values) != count or not np.isfinite(values).all() or np.ptp(values) == 0:
                    break
                signals[name] = values
            if len(signals) != len(CHANNELS):
                continue
            vector = features(signals, rates)
            if vector is not None:
                yield label.participant_id, label.video, label.rating_arousal, start[0], vector
