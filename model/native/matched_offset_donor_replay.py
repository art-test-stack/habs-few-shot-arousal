"""Generate label-safe donor predictions with the verified calibration components."""

from hashlib import sha256
import json
import numpy as np
import pandas as pd
from benchmark.protocol import joint_masks
from benchmark.protocol import later_queries
from category_calibration_arousal import estimate_variances
from benchmark.recordings import checksum as file_hash, ratings_digest
from finetune_arousal import emit, save_or_verify
from frozen_sensor_arousal import trial_digest
from median_fusion_arousal import ordinal_median
from nested_median_penalty import INNER_FOLDS, INNER_SEED_OFFSET, inner_representation
from rating_format_precision import fit_precision
from rating_format_readout import fit_formats
from raw_sensor_residual_arousal import CORRECTION
from replay_best_arousal import ENDPOINT, WAVEFORM, predict_episode, predict_waveform, time_update
from restricted_supervised_encoder import SELECTED
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_arousal import REFERENCE
from semantic_residual_calibration import calibration_parts, probability_mass, semantic_distributions
from session_drift_arousal import fit_drift
from waveform_ordinal_update_arousal import odds_median
PROXY_PENALTY_INDEX = 1


def donor_predictions(fold_path, resume, outer, extra, ratings, features, signals, catalog, embeddings,
                      reference, seed, identity):
    inner_seed = seed + INNER_SEED_OFFSET
    participants = sorted(outer["participant"].unique())
    assignments = np.array_split(np.random.default_rng(inner_seed).permutation(participants), INNER_FOLDS)
    records = reference["variance_selection"]["inner_folds"]
    output, audit = [], []
    for i, (group, record) in enumerate(zip(assignments, records, strict=True), 1):
        relative = fold_path / f"inner_{i}"
        episodes, receipt = replay_inner(relative, resume, outer, extra, ratings, features, signals, catalog,
                                         embeddings, group, record, inner_seed + i, identity)
        output.extend(episodes)
        audit.append(receipt)
    return output, audit


def replay_inner(path, resume, outer, extra, ratings, features, signals, catalog, embeddings, group, record, seed, identity):
    who, clips = joint_masks(outer, group, np.random.default_rng(seed))
    fit = outer.loc[~who & ~clips]
    held = outer.loc[who].assign(held_clip=clips[who])
    forbidden = outer.loc[clips, "clip"]
    additional, allowed = (rows.loc[~rows["participant"].isin(group) & ~rows["clip"].isin(forbidden)]
                           for rows in (extra, ratings))
    for rows in (fit, additional, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])
    day_one = allowed.loc[allowed["day"].eq(1)].drop(columns="category")
    keys = {"seed": seed, "fit_sha256": trial_digest(fit), "held_sha256": trial_digest(held),
            "mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest(), "peer_sha256": ratings_digest(day_one)}
    if any(record[key] != value for key, value in keys.items()):
        raise ValueError("Reuse the original inner joint holdout and its training-only EEG head.")
    context = {**identity, **keys, "extra_sha256": trial_digest(additional),
               "allow_sha256": ratings_digest(allowed), "fixed_projection_index": PROXY_PENALTY_INDEX}
    checkpoint = path / "donor-predictions.json"
    weight_path = path / "waveform.pt"
    if checkpoint.exists():
        archived = json.loads(checkpoint.read_text())
        if not resume or archived["identity"] != context or file_hash(weight_path) != archived["waveform_sha256"]:
            raise ValueError("The donor checkpoint must match both exclusion masks and the frozen model.")
        return archived["episodes"], inner_receipt(archived["episodes"], record, checkpoint)
    y = predict_waveform(weight_path, signals, fit, held, day_one, context, seed, True)
    raw, cdf, tags = semantic_distributions(pd.concat((fit, additional)), held, catalog, embeddings)
    cold = ordinal_median(cdf)
    masses = probability_mass(cdf)
    _, projected = inner_representation(features, fit, held, seed)
    readout = projected @ record["heads"][PROXY_PENALTY_INDEX]
    categories = catalog["default_emotion_label"]
    variance = estimate_variances(allowed)
    drift = fit_drift(additional)
    precision = fit_precision(day_one, seed)["pooled"]
    fmt = fit_formats(day_one, categories, seed)
    odds = odds_median(cdf, cold, CORRECTION * y)
    arrays = y, cdf, cold, ordinal_median(raw), tags
    fitted = drift, precision, fmt, variance, {SELECTED: readout}
    episodes = []
    for _, member in held.groupby("participant", sort=False):
        early, late = later_queries(member)
        if late.empty:
            continue
        s, q = (held.index.get_indexer(part.index) for part in (early, late))
        observed = early["arousal"].to_numpy()
        reference = [calibration_parts(masses, tags, cold, s[:n], q, observed[:n], variance)[0] for n in BUDGETS]
        arms = (REFERENCE, WAVEFORM, ENDPOINT, SELECTED)
        forecasts = {arm: [[] for _ in BUDGETS] for arm in arms}
        scores = {arm: [[] for _ in BUDGETS] for arm in arms}
        start = member["onset"].min()
        predict_episode(held, early, late, start, arrays, fitted, reference, slice(None), forecasts, scores)
        empty = np.empty(0)
        correction = time_update(empty, empty, early["onset"].to_numpy(), start, empty, drift)
        support = ((odds[s] + correction).clip(1., 9.) + CORRECTION * readout[s]).clip(1., 9.)
        episodes.append({"support": early.index.tolist(), "query": late.index.tolist(),
                         "cold_support": support.tolist(), "forecasts": forecasts[SELECTED]})
    save_or_verify(checkpoint, {"identity": context, "waveform_sha256": file_hash(weight_path), "episodes": episodes}, False)
    receipt = inner_receipt(episodes, record, checkpoint)
    emit("matched_offset_inner", outer_panel=identity["panel"], outer_fold=identity["fold"], **receipt)
    return episodes, receipt


def inner_receipt(episodes, record, checkpoint):
    counts = len(episodes), sum(len(item["query"]) for item in episodes)
    if counts != (record["people"], record["queries"]):
        raise ValueError("Every donor episode must use the original inner query roster.")
    return {"seed": record["seed"], "people": counts[0], "queries": counts[1], "checkpoint_sha256": file_hash(checkpoint)}
