"""Stage the last complete 9.5 seconds before each verified HABS clip ends."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import numpy as np
from pyedflib import EdfReader
from arousal_baseline import WINDOW_S, annotation_by_code, load_labels
from extract_donor_reve import LABELS, REVISION
from fewshot_arousal import load_trials
from finetune_arousal import emit, write_atomic, write_json
from frozen_sensor_arousal import trial_digest
from raw_habs_windows import CHANNELS, RATE, load_panel, read_window_recording
from benchmark.recordings import DATASET, checksum as file_hash
CENTER_SECONDS = 1.25
EDGE_SECONDS = 4.


def window_starts(onsets, ends, identity):
    seconds = identity["window_seconds"]
    alignment = identity["window_alignment"]
    if alignment == "clip_onset":
        return onsets
    if alignment == "clip_center":
        starts = onsets + (ends - onsets - seconds) / 2
        edge = identity["edge_window_seconds"]
        if ((starts < onsets + edge) | (starts + seconds > ends - edge)).any():
            raise ValueError("Every center window must lie between the verified edge windows.")
        return starts
    return np.maximum(onsets, ends - seconds)


def clip_ends(path, trials, labels):
    with EdfReader(str(path)) as reader:
        markers = annotation_by_code(reader)
    intervals = {}
    for row in labels.itertuples(index=False):
        starts, ends = markers.get(row.start_marker, []), markers.get(row.end_marker, [])
        if len(starts) != 1 or len(ends) != 1 or ends[0] - starts[0] < WINDOW_S:
            continue
        key = (row.video, starts[0])
        if key in intervals:
            raise ValueError(f"{path} has ambiguous clip and onset markers.")
        intervals[key] = ends[0]
    return np.asarray([intervals[key] for key in zip(trials["clip"], trials["onset"], strict=True)])


def stage_panel(root, trials, source, output, identity, resume):
    if output.exists():
        if not resume:
            raise FileExistsError(f"Use --resume to verify {output}.")
        _, valid = load_panel(output, identity)
        with np.load(output, allow_pickle=False) as archive:
            offsets = archive["start_offsets_seconds"]
        if offsets.shape != (len(trials),) or not np.isfinite(offsets).all() or (offsets < 0).any():
            raise ValueError(f"{output} contains incorrect end-aligned start offsets.")
        return valid, offsets
    people = list(trials.groupby("participant", sort=False).indices.items())
    labels = load_labels(root / LABELS).query("day == 1").groupby("participant_id")
    seconds = identity["window_seconds"]
    values = np.zeros((len(trials), len(CHANNELS), round(seconds * RATE)), dtype=np.float32)
    valid = np.zeros(values.shape[:2], dtype=bool)
    offsets = np.zeros(len(trials))

    def read_person(item):
        person, rows = item
        relative = f"PREPROCESSED/{person}/{person}_day-1_task-emotion-video_multimodal.bdf"
        recording = root / relative
        subset = trials.iloc[rows]
        onsets = subset["onset"].to_numpy()
        ends = clip_ends(recording, subset, labels.get_group(person))
        if seconds < WINDOW_S and (ends - onsets < 2 * seconds).any():
            raise ValueError("Every benchmark clip must contain two nonoverlapping short windows.")
        starts = window_starts(onsets, ends, identity)
        signals, present = read_window_recording(recording, starts, source[relative], seconds)
        return rows, signals, present, starts - onsets

    with ThreadPoolExecutor(max_workers=3) as workers:
        for number, (rows, signals, present, delay) in enumerate(workers.map(read_person, people), 1):
            values[rows], valid[rows], offsets[rows] = signals, present, delay
            emit("end_aligned_recording", panel=root.name, recordings=number, total=len(people), windows=len(rows))

    def save(pending):
        with pending.open("wb") as handle:
            np.savez(handle, identity=json.dumps(identity, sort_keys=True), signals=values, valid=valid,
                     start_offsets_seconds=offsets)

    write_atomic(output, save)
    return valid, offsets


def stage_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data", type=Path, action="append", required=True)
    for argument in ("provenance", "labels-source", "onset-archive", "out"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    return parser


def stage_archive(args, seconds, alignment):
    onset_path = args.onset_archive / "manifest.json"
    onset, provenance, labels = [json.loads(path.read_text()) for path in (onset_path, args.provenance, args.labels_source)]
    pinned = (DATASET, provenance["bucket"], REVISION)
    if ((provenance["canonical_repo"], provenance["revision"]) != (DATASET, REVISION)
            or (labels["dataset"], labels["bucket"], labels["revision"]) != pinned
            or {file_hash(root / LABELS) for root in args.data} != {labels["labels_sha256"]}
            or onset["configuration"]["labels_sha256"] != labels["labels_sha256"]
            or onset["configuration"]["recordings_provenance_sha256"] != file_hash(args.provenance)):
        raise ValueError("The two window positions must share the verified HABS labels and recordings.")
    short = seconds < WINDOW_S
    if short and alignment == "clip_end" and (onset["configuration"].get("window_alignment") != "clip_onset"
                                               or onset["configuration"]["window_seconds"] != seconds):
        raise ValueError("The short end-aligned view requires the matching short onset archive.")
    if alignment == "clip_center" and (seconds != CENTER_SECONDS
            or onset["configuration"].get("window_alignment") != "clip_onset"
            or onset["configuration"]["window_seconds"] != EDGE_SECONDS):
        raise ValueError("The center window needs the existing four-second onset reference.")
    config = {"version": 1, "dataset": DATASET, "bucket": provenance["bucket"], "revision": REVISION,
              "recordings_provenance_sha256": file_hash(args.provenance), "labels_sha256": labels["labels_sha256"],
              "window_alignment": alignment, "window_seconds": seconds, "sample_rate": RATE,
              "channels": list(CHANNELS), "onset_manifest_sha256": file_hash(onset_path)}
    if alignment == "clip_center":
        config["edge_window_seconds"] = EDGE_SECONDS
    source = {record["path"]: record for record in provenance["matched"]}
    panels = {}
    for root in args.data:
        trials = load_trials(root)[0].assign(panel=root.name)
        identity = {**config, "panel": root.name, "rows": len(trials), "trial_sha256": trial_digest(trials)}
        first = onset["panels"][root.name]
        if any(identity[key] != first["identity"][key] for key in ("rows", "trial_sha256")):
            raise ValueError("The onset and end-aligned archives must cover identical trials.")
        output = args.out / f"{root.name}.npz"
        valid, offsets = stage_panel(root, trials, source, output, identity, args.resume)
        available = valid.sum(axis=0).tolist()
        if not short and (available != first["available_per_channel"] or not valid.all()):
            raise ValueError("Every currently matched trial must retain all 21 recorded channels.")
        if short and not valid.any(axis=1).all():
            raise ValueError("Each short window must retain at least one recorded channel.")
        summary = {"identity": identity, "sha256": file_hash(output), "available_per_channel": available,
                   "start_offset_quartiles_seconds": np.quantile(offsets, [.25, .5, .75]).tolist(),
                   "windows_after_onset": int((offsets > 0).sum())}
        panels[root.name] = summary
        emit("end_aligned_panel", panel=root.name, windows=len(trials), fully_covered=int(valid.all(axis=1).sum()))
    path = args.out / "manifest.json"
    report = {"configuration": config, "panels": panels}
    if path.exists() and (not args.resume or json.loads(path.read_text()) != report):
        raise ValueError("The end-aligned archive must replay exactly.")
    write_json(path, report)
