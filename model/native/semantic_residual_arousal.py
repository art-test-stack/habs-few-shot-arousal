"""Correct historical calibrated arousal forecasts using frozen physiology."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from arousal_baseline import load_labels
from benchmark.protocol import later_queries
from category_calibration_arousal import estimate_variances
from compare_stimulus_encoders import paired_results
from expanded_frozen_donor_arousal import load_expansion
from extract_donor_reve import LABELS
from finetune_arousal import emit, save_or_verify
from frozen_sensor_arousal import trial_digest
from median_fusion_arousal import ordinal_median
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, physiological_design, score_participant
from pooled_reve_meta_arousal import SHOTS, participant_groups
from raw_sensor_residual_arousal import CORRECTION
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_calibration import calibration_parts, probability_mass, semantic_cdf, theme_vectors
from semantic_residual_readout import (
    GRID, INNER_FOLDS, INNER_SEED, MULTIPLIER_PENALTY, READOUT_PENALTY, SHUFFLE_OFFSET, fit_residual_readouts,
)
from benchmark.recordings import checksum as file_hash
from tag_sensor_arousal import load_catalog
REFERENCE, ALIGNED, SHUFFLED = "semantic_calibration", "calibrated_residual_readout", "within_clip_shuffled_readout"
ARMS = (REFERENCE, ALIGNED, SHUFFLED)
PAIRS = ((REFERENCE, ALIGNED), (REFERENCE, SHUFFLED), (SHUFFLED, ALIGNED))
ARCHIVE_SHA256 = "7f7104ed4cfaa5cc3dc0605da8052b86cb26d8781b6e7a64cf16bf47b3972adb"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    for name in ("reve", "timestral", "provenance", "roster", "donors", "extra-reve", "extra-timestral", "clip-model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--archived-forecasts", type=Path, help="Verify the recovered historical forecasts when available.")
    parser.add_argument("--panel")
    parser.add_argument("--fold", type=int, choices=range(1, OUTER_FOLDS + 1))
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(smoke_donors=None)
    args = parser.parse_args()
    if tuple(path.name for path in args.data) != PANELS:
        parser.error("Pass all four original data panels in order.")
    if (args.panel is None) != (args.fold is None) or (args.panel and args.panel not in PANELS):
        parser.error("Choose an original panel and fold together for a smoke run.")
    return args


def verify_historical(recovered, fit_sha, held_sha, state, forecasts):
    if recovered is None:
        return
    if recovered["fit_sha256"] != fit_sha or recovered["held_sha256"] != held_sha:
        raise ValueError("The comparison must use the original archived trial and training rosters.")
    historical = recovered["development"]
    recorded_splits = [{key: split[key] for key in expected} for split, expected in zip(state["parts"], recovered["partitions"], strict=True)]
    if (recorded_splits != recovered["partitions"] or state["selected_multipliers"] != historical["selected_multipliers"]
            or state["mae_by_multipliers"] != historical["mae_by_multipliers"]
            or forecasts != recovered["forecasts"]):
        raise ValueError("The semantic prior, donor selection and held predictions must reproduce the recovered archive.")


def replay_fold(args, features, peripheral, trials, ratings, catalog, embeddings, panel, group, fold,
                proof, config, recovered, scores):
    name = panel["panel"].iloc[0]
    seed = OUTER_SEED + fold
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    keys = {"panel": name, "fold": fold, "held_sha256": trial_digest(held),
            "holdout_mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest()}
    if any(keys[key] != proof[key] for key in keys):
        raise ValueError("The experiment must use the original participant and clip holdouts.")
    excluded = panel.loc[clips, "clip"]
    fit = trials.loc[~trials["participant"].isin(group) & ~trials["clip"].isin(excluded)]
    allowed = ratings.loc[~ratings["participant"].isin(group) & ~ratings["clip"].isin(excluded)]
    for rows in (fit, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])

    train, test, transform = physiological_design(features, peripheral, fit, held, seed)
    multipliers, heads, trained = fit_residual_readouts(fit, allowed, catalog, embeddings, train, fold)
    physiology = np.stack([CORRECTION * (test @ head) for head in heads])
    cdf, tags = semantic_cdf(fit, held, catalog, embeddings)
    mass, cold = probability_mass(cdf), ordinal_median(cdf)
    variance = estimate_variances(allowed)
    forecasts = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    people = count = pairs = 0
    for _, member in held.groupby("participant", sort=False):
        early, late = later_queries(member)
        if late.empty:
            continue
        s, q = (held.index.get_indexer(rows.index) for rows in (early, late))
        ratings_early = early["arousal"].to_numpy()
        for n in BUDGETS:
            full, global_delta, local_delta = calibration_parts(mass, tags, cold, s[:n], q, ratings_early[:n], variance)
            base = (full + (multipliers[0] - 1) * global_delta + (multipliers[1] - 1) * local_delta).clip(1, 9)
            changes = physiology[:, q] - (physiology[:, s[:n]].mean(axis=1, keepdims=True) if n else 0.)
            for arm, predict in zip(ARMS, (base, *(base + changes).clip(1, 9)), strict=True):
                result = score_participant(late, predict)
                scores[arm][n].append(result)
                forecasts[arm][n].extend(predict.tolist())
        people += 1
        count += len(q)
        pairs += result["pairs"]
    if (people, count, pairs) != (proof["people"], proof["queries"], proof["ranking_pairs"]):
        raise ValueError("Every rating budget must score the original fixed later queries.")

    fit_sha = trial_digest(fit)
    verify_historical(recovered, fit_sha, keys["held_sha256"], trained, forecasts[REFERENCE])
    identity = {**config, **keys, "fit_sha256": fit_sha}
    out = args.out / name / f"fold_{fold}" / "semantic-residual.json"
    save_or_verify(out, {"identity": identity, "readout": transform, "donors": trained, "forecasts": forecasts}, args.resume)
    audit = {**keys, "queries": count, "donor_queries": trained["queries"], "donor_people": trained["participants"],
             "active_coefficients": [int(np.count_nonzero(head)) for head in heads], "checkpoint_sha256": file_hash(out)}
    emit("semantic_residual_fold", **audit)
    return audit


def main():
    args = parse_args()
    original, features, proof, sources = load_sources(args)
    extra, extra_peripheral, embeddings, expansion = load_expansion(args, sources, original)
    trials = pd.concat((original, extra), ignore_index=True)
    peripheral = np.column_stack([np.stack(original[name]) for name in ("peripheral", "eda_dynamics")])
    peripheral = np.concatenate((peripheral, extra_peripheral))
    features = {name: np.concatenate((values, embeddings[name])) for name, values in features.items()}
    labels = args.data[0] / LABELS
    catalog = load_catalog(labels)
    ratings = load_labels(labels).rename(columns={"participant_id": "participant", "video": "clip", "rating_arousal": "arousal"})
    ratings = ratings.loc[ratings["day"].isin((1, 2))]
    ratings = ratings.assign(category=catalog["default_emotion_label"].reindex(ratings["clip"]).to_numpy())
    if ratings["category"].isna().any():
        raise ValueError("Official ratings must have a predefined clip category.")
    vectors, theme_sha = theme_vectors(args.clip_model, args.out / "theme-embeddings.npz", catalog, file_hash(labels))

    recovered = {}
    if args.archived_forecasts is not None:
        if file_hash(args.archived_forecasts) != ARCHIVE_SHA256:
            raise ValueError("The optional verification archive must be the pinned historical recovery.")
        archive = json.loads(args.archived_forecasts.read_text())
        recovered = {(row["panel"], row["fold"]): row for row in archive["folds"]}
        if recovered.keys() != proof.keys():
            raise ValueError("The historical archive must cover all original folds.")
    config = {"sources": sources, "expansion": expansion, "themes_sha256": theme_sha, "budgets": list(BUDGETS),
              "fixed_benchmark_ratings": SHOTS, "inner_folds": INNER_FOLDS, "inner_seed": INNER_SEED,
              "multipliers": GRID.tolist(), "multiplier_penalty": MULTIPLIER_PENALTY, "readout_penalty": READOUT_PENALTY,
              "shuffle_seed_offset": SHUFFLE_OFFSET, "correction": CORRECTION, "version": 1,
              "sklearn_version": sklearn.__version__, "archive_sha256": ARCHIVE_SHA256 if recovered else None}
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds = []
    for name, panel in original.groupby("panel", sort=False):
        for fold, group in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                folds.append(replay_fold(args, features, peripheral, trials, ratings, catalog, vectors, panel, group, fold,
                                         proof[key], config, recovered.get(key), scores))
    frames = {arm: [pd.DataFrame(participants) for participants in budgets] for arm, budgets in scores.items()}
    metrics = {str(n): {f"{arm}_vs_{ref}": paired_results(frames[ref][n], frames[arm][n])
                        for ref, arm in PAIRS} for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f"{ALIGNED}_vs_{REFERENCE}"]
        if len(folds) != 20 or (six["people"], six["trials"], six["non_tied_distinct_clip_pairs"]) != (77, 341, 793):
            raise ValueError("Score every original joint holdout fold.")
    filename = "results.json" if args.panel is None else f"smoke-{args.panel}-{args.fold}.json"
    save_or_verify(args.out / filename, {"configuration": config, "folds": len(folds), "fold_audit": folds,
                                        "budget_metrics": metrics}, args.resume)


if __name__ == "__main__":
    main()
