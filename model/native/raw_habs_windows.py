"""Stage verified short EEG and peripheral windows for an isolated benchmark fit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from pyedflib import EdfReader
from scipy.signal import resample
from arousal_baseline import WINDOW_S
from extract_donor_reve import LABELS, REVISION
from fewshot_arousal import load_trials
from finetune_arousal import emit, write_atomic, write_json
from frozen_sensor_arousal import trial_digest
from benchmark.recordings import DATASET, checksum as file_hash
CHANNELS = ("Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "C4", "T8", "P7", "P3", "Pz", "P4", "P8",
            "O1", "O2", "ECG", "GSR", "Resp")
RATE = 128
SAMPLES = round(WINDOW_S * RATE)


def read_recording(path, onsets, expected):
    return read_window_recording(path, onsets, expected, WINDOW_S)


def read_window_recording(path, onsets, expected, seconds):
    if path.stat().st_size != expected["bytes"] or file_hash(path) != expected["sha256"]:
        raise ValueError(f"{path} differs from the certified mirror recording.")
    samples = round(seconds * RATE)
    result = np.zeros((len(onsets), len(CHANNELS), samples), dtype=np.float32)
    valid = np.zeros(result.shape[:2], dtype=bool)
    with EdfReader(str(path)) as reader:
        names, limits = reader.getSignalLabels(), reader.getNSamples()
        for index, name in enumerate(CHANNELS):
            if names.count(name) != 1:
                continue
            channel = names.index(name)
            rate = reader.getSampleFrequency(channel)
            count = round(seconds * rate)
            if count < 2:
                continue
            for row, onset in enumerate(onsets):
                start = round(onset * rate)
                if start < 0 or start + count > limits[channel]:
                    continue
                values = reader.readSignal(channel, start, count)
                if len(values) == count and np.isfinite(values).all() and np.ptp(values) > 0:
                    result[row, index] = values if count == samples else resample(values, samples)
                    valid[row, index] = True
    return result, valid


def load_panel(path, expected):
    samples = round(expected["window_seconds"] * RATE)
    with np.load(path, allow_pickle=False) as saved:
        if json.loads(saved["identity"].item()) != expected:
            raise ValueError(f"{path} describes a different day, participant or raw window.")
        signals, valid = saved["signals"], saved["valid"]
    if (signals.shape != (expected["rows"], len(CHANNELS), samples) or valid.shape != signals.shape[:2]
            or valid.dtype != np.bool_ or not np.isfinite(signals).all() or not (signals[~valid] == 0).all()):
        raise ValueError(f"{path} does not contain finite, aligned raw windows.")
    return signals, valid


def stage_panel(root, trials, sources, path, identity, resume):
    if path.exists():
        if not resume:
            raise FileExistsError(f"Use --resume to verify {path}.")
        return load_panel(path, identity)[1]
    people = list(trials.groupby("participant", sort=False).indices.items())
    signals = np.zeros((len(trials), len(CHANNELS), SAMPLES), dtype=np.float32)
    present = np.zeros(signals.shape[:2], dtype=bool)

    def read_person(item):
        person, ix = item
        relative = f"PREPROCESSED/{person}/{person}_day-1_task-emotion-video_multimodal.bdf"
        values, valid = read_recording(root / relative, trials.iloc[ix]["onset"].to_numpy(), sources[relative])
        return ix, values, valid

    with ThreadPoolExecutor(max_workers=3) as workers:
        for i, (positions, values, valid) in enumerate(workers.map(read_person, people), 1):
            signals[positions], present[positions] = values, valid
            emit("raw_sensor_recorded", panel=root.name, recordings=i, total=len(people), windows=len(positions))

    def save(pending):
        with pending.open("wb") as handle:
            np.savez(handle, identity=json.dumps(identity, sort_keys=True), signals=signals, valid=present)

    write_atomic(path, save)
    return present


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--labels-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    provenance = json.loads(args.provenance.read_text())
    labels = json.loads(args.labels_source.read_text())
    if ((provenance["canonical_repo"], provenance["revision"]) != (DATASET, REVISION)
            or (labels["dataset"], labels["bucket"], labels["revision"]) != (DATASET, provenance["bucket"], REVISION)
            or {file_hash(root / LABELS) for root in args.data} != {labels["labels_sha256"]}):
        raise ValueError("Windows and trial markers must come from the same verified HABS mirror.")
    records = {row["path"]: row for row in provenance["matched"]}
    config = {"version": 1, "dataset": DATASET, "revision": REVISION, "bucket": provenance["bucket"],
              "recordings_provenance_sha256": file_hash(args.provenance), "labels_sha256": labels["labels_sha256"],
              "channels": list(CHANNELS), "sample_rate": RATE, "window_seconds": WINDOW_S}
    panels = {}
    for root in args.data:
        trials = load_trials(root)[0].assign(panel=root.name)
        identity = {**config, "panel": root.name, "trial_sha256": trial_digest(trials), "rows": len(trials)}
        path = args.out / f"{root.name}.npz"
        valid = stage_panel(root, trials, records, path, identity, args.resume)
        panels[root.name] = {"identity": identity, "sha256": file_hash(path), "available_per_channel": valid.sum(axis=0).tolist()}
        emit("raw_sensor_panel_complete", panel=root.name, windows=len(trials), fully_covered=int(valid.all(axis=1).sum()))
    report = {"configuration": config, "panels": panels}
    path = args.out / "manifest.json"
    if path.exists() and (not args.resume or json.loads(path.read_text()) != report):
        raise ValueError("The raw archive manifest changed after replay.")
    write_json(path, report)


if __name__ == "__main__":
    main()
