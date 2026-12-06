"""Compare sensor-conditioned calibration on the fixed HABS holdout."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from canonical_encoder_fusion import MIXED, aligned_views, representations
from extract_donor_reve import LABELS
from fewshot_arousal import load_trials
from frozen_encoder_fusion import projected
from frozen_sensor_arousal import load_frozen_sensor, trial_digest
from benchmark.recordings import checksum as file_hash, verify_day1_video_sources
from benchmark.scoring import score_participant
PANELS = ("earlier_calibration", "replay", "replay_remainder", "unallocated")
LABEL_SHA256 = "c981a6836dfcd6af2b4c68ca3fab0283453f934522217b7b5c66e03119430fcd"


def load_panel(root):
    rows, _ = load_trials(root)
    return rows.assign(panel=root.name)


def read_encoder(path, original, name):
    vectors, identity = load_frozen_sensor(path, original, name)
    panels = {}
    for name, rows in original.groupby("panel", sort=False):
        file = path.with_name(f"{path.stem}.{name}.checkpoint.npz")
        with np.load(file, allow_pickle=False) as checkpoint:
            receipt = json.loads(checkpoint["identity"].item())
            expected = {**identity, "panel": name, "trials": trial_digest(rows), "eeg_sha256": receipt["eeg_sha256"]}
            if receipt != expected or not np.array_equal(checkpoint["features"], vectors[rows.index]):
                raise ValueError(f"{file} must match the restored encoder and trial ledger.")
        panels[name] = {"sha256": file_hash(file), "eeg_sha256": receipt["eeg_sha256"]}
    return vectors, {"archive_sha256": file_hash(path), "identity": identity, "panels": panels}


def load_sources(args):
    paths = {file_hash(root / LABELS) for root in args.data}
    if paths != {LABEL_SHA256}:
        raise ValueError("The benchmark must reuse the pinned official HABS rating file.")
    provenance = verify_day1_video_sources(args.provenance, args.data)
    with ProcessPoolExecutor(max_workers=3) as executor:
        original = pd.concat(list(executor.map(load_panel, args.data)), ignore_index=True)
    roster = json.loads(args.roster.read_text())
    if ((len(original), original["participant"].nunique()) != (3155, 92)
            or roster["trial_sha256"] != trial_digest(original)):
        raise ValueError("The raw inputs must reproduce all original eligible trial rows in order.")
    extracted = {name: read_encoder(getattr(args, name), original, name) for name in ("reve", "timestral")}
    archives = {name: value[1] for name, value in extracted.items()}
    if any(archives["reve"]["panels"][panel]["eeg_sha256"] != archives["timestral"]["panels"][panel]["eeg_sha256"]
           for panel in PANELS):
        raise ValueError("The two encoders must use the same normalized EEG on every original trial.")
    features = {name: value[0] for name, value in extracted.items()}
    proof = {(record["panel"], record["fold"]): record for record in roster["fold_roster"]}
    sources = {"recordings_sha256": provenance, "roster_sha256": file_hash(args.roster), "encoders": archives}
    return original, features, proof, sources


def physiological_design(features, peripheral, fit, held, seed):
    donors = tuple(fit.groupby("participant", sort=False).indices.values())
    weights = 1. / (fit.groupby("participant")["clip"].transform("size").to_numpy() * len(donors))
    projection = {name: projected(features[name], fit.index, held.index, donors, weights, seed)
                  for name in ("reve", "timestral")}
    views, rotation = aligned_views([item[:2] for item in projection.values()], weights)
    designs, scale = representations(views, weights)
    from_fit, from_held = designs[MIXED]
    peripheral_fit = peripheral[fit.index].copy()
    peripheral_center = np.average(peripheral_fit, axis=0, weights=weights)
    for rows in donors:
        peripheral_fit[rows] -= peripheral_fit[rows].mean(axis=0)
    peripheral_scale = np.maximum(1e-8, np.sqrt(np.average(peripheral_fit ** 2, axis=0, weights=weights)))
    train = np.column_stack((from_fit, peripheral_fit / peripheral_scale))
    test = np.column_stack((from_held, (peripheral[held.index] - peripheral_center) / peripheral_scale))
    state = {"encoders": {name: value[2] for name, value in projection.items()},
             "rotation": rotation, "scale": scale, "peripheral_center": peripheral_center.tolist(),
             "peripheral_scale": peripheral_scale.tolist()}
    return train, test, state
