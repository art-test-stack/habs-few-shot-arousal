"""Rebuild the one-lead ECG and six-lead REVE readouts from pinned features."""

import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.optimize import minimize

from .assets import REVE_MODEL, REVE_POSITIONS
from .metadata import clip_tags, later_labels, load_similarity, metadata_context, metadata_forecast
from .protocol import BUDGETS, digest, episodes, labels_path, nested_splits
from .recordings import EEG, checked_json, checksum, load_labels
from .scoring import LOW_SENSORS, METADATA

CLIP_FILE = "clip.npz"
REVE_FILE = "reve.npz"
CARDIAC_DIR = "ecg-features"
CARDIAC_MANIFEST_SHA256 = "d1f617f988f56777e600082241add77c63cbba52c0330b1b0a2c8e7182bfee93"
REVE_SHA256 = "99d6c4f7ee70bdb432af9834122a17f389417181cdde05212141b560b8fea216"
REVE_WIDTH, DIMENSIONS = 512, 12
SHOTS = 6
PENALTY, SMOOTHNESS, CAP = .10, .05, .75


def load_ecg(source, rows):
    receipt = checked_json(source / "manifest.json", CARDIAC_MANIFEST_SHA256)
    if receipt["configuration"]["trial_sha256"] != digest(rows):
        raise ValueError("The ECG feature archive must match the fixed roster.")
    checks = {(item["panel"], item["participant"]): item for item in receipt["recordings"]}
    values = np.empty((len(rows), 2))
    for (panel, person), group in rows.groupby(["panel", "participant"], sort=False):
        entry = checks[panel, person]
        block = checked_json(source / panel / f"{person}.json", entry["sha256"])["trials"]
        if entry["recording_trials"] != digest(group) or len(block) != len(group):
            raise ValueError("The ECG measurements must match the recording's trial order.")
        values[group.index] = [record["current"] for record in block]
    if not np.isfinite(values).all():
        raise ValueError("The fit requires measured heart rate and log RMSSD for each trial.")
    return values


def load_reve(path, rows, *, regenerated=False):
    if not regenerated and checksum(path) != REVE_SHA256:
        raise ValueError("Use the pinned six-lead REVE feature archive.")
    with np.load(path, allow_pickle=False) as archive:
        matrix = archive["features"]
        identity = json.loads(archive["identity"].item())
    if (identity["trials"] != digest(rows) or matrix.shape != (len(rows), 3 * REVE_WIDTH)
            or not np.isfinite(matrix).all()):
        raise ValueError("The EEG features must match the fixed trial order.")
    if regenerated:
        expected = {"model": REVE_MODEL, "positions": REVE_POSITIONS, "channels": list(EEG),
                    "pooling": "early_middle_late", "device": "cpu"}
        if any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError("Regenerated EEG features must use the pinned REVE snapshots and six-lead pooling.")
    return matrix.reshape(len(rows), 3, REVE_WIDTH).mean(axis=1, dtype=np.float64)


def scale_ecg(values, train):
    groups = [values[person.index] for _, person in train.groupby("participant", sort=False)]
    centers = [group.mean(axis=0) for group in groups]
    center = np.mean(centers, axis=0)
    deviation = np.sqrt(np.mean([np.square(group - mean).mean(axis=0)
                                 for group, mean in zip(groups, centers, strict=True)], axis=0)).clip(1e-8)
    return ((values - center) / deviation).clip(-4., 4.)


def project_reve(values, train):
    within = values[train.index].copy()
    for positions in train.groupby("participant", sort=False).indices.values():
        within[positions] -= within[positions].mean(axis=0)
    covariance = within.T @ within / len(within)
    width = covariance.shape[0]
    eigenvalues, directions = eigh(covariance, subset_by_index=(width - DIMENSIONS, width - 1))
    if eigenvalues[0] <= 0:
        raise ValueError("Expected varying EEG directions in the fit roster.")
    directions *= np.sign(directions[np.argmax(abs(directions), axis=0), np.arange(DIMENSIONS)])
    return values @ directions / np.sqrt(eigenvalues.sum())


def contrast(values, support, query):
    return values[query] - values[support].mean(axis=0)


def fit(design, y, w):
    def objective(coef):
        residual = design @ coef - y
        distance = np.hypot(residual, SMOOTHNESS)
        return (w @ distance + .5 * PENALTY * (coef @ coef),
                design.T @ (w * residual / distance) + PENALTY * coef)

    result = minimize(objective, np.zeros(design.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-8})
    if not (np.isfinite(result.x).all() and np.max(np.abs(result.jac)) < 1e-6):
        raise RuntimeError("The matched residual readout did not converge.")
    return result.x


def donor_batches(train, held, fold, metadata):
    for inner_fit, inner_held in nested_splits(train, fold):
        blocked = pd.concat((held, inner_held))
        context = metadata_context(inner_held, blocked, *metadata)
        batch = []
        for support, query in episodes(inner_held):
            sources = support.index[:SHOTS]
            cold = metadata_forecast(context, inner_held, sources, query.index,
                                     support.arousal.to_numpy()[:SHOTS])[SHOTS]
            batch.append((sources.to_numpy(), query.index.to_numpy(), query.arousal.to_numpy() - cold))
        yield inner_fit, batch


def load_inputs(source, data_dir, rows):
    clip = source / CLIP_FILE
    reve = source / REVE_FILE
    cardiac = source / CARDIAC_DIR
    if not clip.is_file():
        if reve.exists() or cardiac.exists():
            raise ValueError(f"Low-sensor calibration requires {clip}.")
        return None
    context = metadata_inputs(labels_path(data_dir), load_similarity(clip))
    ecg_values = load_ecg(cardiac, rows) if cardiac.exists() else None
    reve_values = load_reve(reve, rows) if reve.exists() else None
    return context, ecg_values, reve_values


def metadata_inputs(table, similarity):
    labels = load_labels(table).obj.rename(columns={"participant_id": "participant", "video": "clip",
                                                   "rating_arousal": "arousal"})
    return labels, later_labels(table), clip_tags(table), similarity


def fold_forecasts(inputs, train, held, fold):
    metadata, ecg, reve = inputs
    context = metadata_context(held, held, *metadata)
    heads = {}
    coverage = (0, 0)
    if ecg is not None or reve is not None:
        batches = list(donor_batches(train, held, fold, metadata))
        cases = [episode for _, batch in batches for episode in batch]
        y = np.concatenate([residual for _, _, residual in cases])
        coverage = len(cases), len(y)
        if ecg is not None:
            w = np.concatenate([np.full(len(q), 1. / len(q)) for _, q, _ in cases])
            designs = []
            for fit_rows, batch in batches:
                coordinates = scale_ecg(ecg, fit_rows)
                designs.extend(contrast(coordinates, s, q) for s, q, _ in batch)
            heads[LOW_SENSORS[0]] = scale_ecg(ecg, train), fit(np.concatenate(designs), y, w / w.sum())
        if reve is not None:
            coordinates = project_reve(reve, train)
            w = np.concatenate([np.full(len(q), 1. / (len(q) * len(cases))) for _, q, _ in cases])
            designs = np.concatenate([contrast(coordinates, s, q) for s, q, _ in cases])
            heads[LOW_SENSORS[1]] = coordinates, fit(designs, y, w)

    forecasts = {name: [] for name in (METADATA, *heads)}
    for support, query in episodes(held):
        s, q = support.index.to_numpy(), query.index.to_numpy()
        baseline = metadata_forecast(context, held, support.index, query.index, support.arousal.to_numpy())
        forecasts[METADATA].append(baseline)
        for name, (values, coef) in heads.items():
            changes = [np.zeros(len(q))]
            for n in BUDGETS[1:]:
                changes.append((contrast(values, s[:n], q) @ coef).clip(-CAP, CAP))
            forecasts[name].append((baseline + np.stack(changes)).clip(1., 9.))
    return {name: np.concatenate(blocks, axis=1) for name, blocks in forecasts.items()}, coverage
