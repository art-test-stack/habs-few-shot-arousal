"""Rebuild the archived six-rating HABS benchmark from verified inputs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import sklearn
import torch
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from arousal_baseline import load_labels
from benchmark.protocol import later_queries
from canonical_encoder_fusion import fit_canonical
from category_calibration_arousal import category_changes, estimate_variances
from censored_rating_offset import offsets
from compare_stimulus_encoders import paired_results
from episodic_median_head import MEDIAN, fit_episodic
from expanded_frozen_donor_arousal import load_expansion
from benchmark.recordings import checked_json, checksum as file_hash, ratings_digest
from extract_donor_reve import LABELS
from finetune_arousal import emit, save_or_verify, write_atomic
from frozen_encoder_fusion import fit_fusion
from frozen_sensor_arousal import trial_digest
from median_fusion_arousal import ordinal_median
from nested_median_penalty import TUNED, tuned_head
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from pooled_reve_meta_arousal import OFFSET_SHRINKAGE, SHOTS, participant_groups
from rating_format_precision import fit_precision
from rating_format_readout import fit_formats, posterior
from raw_sensor_residual_arousal import (
    ALIGNED, CORRECTION, EPOCHS, ChangeRegressor, matched_onset_archive, model_predictions, normalized_inputs,
    train_model, training_residuals, verified_panel,
)
from restricted_supervised_encoder import RESTRICTED, SELECTED, fit_restricted
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_arousal import REFERENCE
from semantic_residual_calibration import semantic_distributions, theme_vectors
from session_drift_arousal import MAX_DISTANCE_MINUTES, SECONDS_PER_MINUTE, SLOPE_PENALTY, fit_drift, shift
from tag_sensor_arousal import load_catalog
from waveform_ordinal_update_arousal import odds_median
WAVEFORM, ENDPOINT = "waveform_odds", "endpoint_aware"
ARMS = (REFERENCE, WAVEFORM, ENDPOINT, TUNED, RESTRICTED, SELECTED)
PAIRS = ((REFERENCE, WAVEFORM), (REFERENCE, SELECTED), (ENDPOINT, SELECTED), (TUNED, SELECTED))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    for name in ("reve", "timestral", "provenance", "roster", "donors", "extra-reve", "extra-timestral",
                 "clip-model", "semantic", "onset", "end", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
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


def load_waveforms(args, original, sources, labels_hash):
    onset_path, end_path = (root / "manifest.json" for root in (args.onset, args.end))
    final = json.loads(end_path.read_text())
    onset = matched_onset_archive(onset_path, final)
    config = final["configuration"]
    if (config["recordings_provenance_sha256"] != sources["recordings_sha256"]
            or config["labels_sha256"] != labels_hash
            or set(onset["panels"]) != set(final["panels"]) or set(final["panels"]) != set(PANELS)):
        raise ValueError("The waveform archive must use the exact four HABS panels and verified sources.")
    values, valid = [], []
    for _, panel in original.groupby("panel", sort=False):
        first, a = verified_panel(args.onset, onset, panel)
        last, b = verified_panel(args.end, final, panel)
        if not np.array_equal(a, b):
            raise ValueError("Both waveform windows must preserve the same available channels.")
        values.append(np.concatenate((first, last), axis=-1))
        valid.append(a)
    hashes = {"onset_sha256": file_hash(onset_path), "end_sha256": file_hash(end_path)}
    return (np.concatenate(values), np.concatenate(valid)), hashes


def predict_waveform(path, inputs, fit, held, ratings, identity, seed, resume):
    train, test, center, spread = normalized_inputs(*inputs, fit.index.to_numpy(), held.index.to_numpy())
    if path.exists():
        if not resume:
            raise FileExistsError(f"Use --resume to verify {path}.")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["identity"] != identity or not torch.equal(state["center"], center)
                or not torch.equal(state["spread"], spread)):
            raise ValueError("The waveform checkpoint must match the verified fold and training-only normalization.")
    else:
        params, losses = train_model(train, training_residuals(fit, ratings), seed, identity["panel"], identity["fold"],
                                     ALIGNED)
        state = {"identity": identity, "params": params, "losses": losses, "center": center, "spread": spread}

        def write(pending):
            with pending.open("wb") as stream:
                torch.save(state, stream)

        write_atomic(path, write)
    return model_predictions(state["params"], test, ChangeRegressor)


def time_update(support, ratings, timing, earliest, cold, drift):
    center = support.mean() if len(support) else earliest
    distance = ((timing - center) / SECONDS_PER_MINUTE).clip(0, MAX_DISTANCE_MINUTES)
    offset = (support - center) / SECONDS_PER_MINUTE
    slope = (offset @ (ratings - cold)) / (offset @ offset + SLOPE_PENALTY)
    return shift(distance, slope, drift["population_slope"], drift["personal_gain"])


def predict_episode(held, early, late, start, arrays, fits, baseline, span, forecasts, scores):
    waveform, distributions, cold, raw_cold, tags = arrays
    drift, precision, fmt, category_variance, encoders = fits
    support, query = (held.index.get_indexer(part.index) for part in (early, late))
    time = early["onset"].to_numpy()
    values = early["arousal"].to_numpy()
    timing = late["onset"].to_numpy()
    elapsed = ((time - start) / SECONDS_PER_MINUTE).clip(0, MAX_DISTANCE_MINUTES)
    center = cold[support] + shift(elapsed, 0., drift["population_slope"], 0.)
    for n in BUDGETS:
        s, given = support[:n], values[:n]
        base = np.asarray(baseline[n][span])
        correction = CORRECTION * (waveform[query] - (waveform[s].mean() if n else np.float32(0)))
        if n == SHOTS:
            residual = given - raw_cold[s]
            local, _, _ = category_changes(tags[s], tags[query], residual, category_variance)
            rounding = raw_cold[query] + OFFSET_SHRINKAGE * residual.mean() + local
            correction = (base + ((rounding + correction) - rounding)) - base
        odds = odds_median(distributions[query], base, correction)
        timed = (odds + time_update(time[:n], given, timing, start, cold[s], drift)).clip(1., 9.)
        point, gaussian, _ = offsets(given, center[:n], precision)
        endpoint = (timed + (gaussian - point)).clip(1., 9.)
        estimates = {REFERENCE: base, WAVEFORM: odds, ENDPOINT: endpoint.copy()}
        for arm, readout in encoders.items():
            anchored = readout[query] - (readout[s].mean() if n else 0.)
            estimates[arm] = (endpoint + CORRECTION * anchored).clip(1., 9.)
        if n:
            prob = posterior(given, fmt)[0]
            for arm in (ENDPOINT, *encoders):
                estimate = estimates[arm]
                estimate += prob * (np.rint(estimate) - estimate)
        for arm, estimate in estimates.items():
            forecasts[arm][n].extend(estimate.tolist())
            scores[arm][n].append(score_participant(late, estimate))


def replay_fold(args, original, donors, features, physiological, ratings, catalog, embeddings,
                panel, group, fold, proof, semantic_hash, config, scores):
    name = panel["panel"].iloc[0]
    seed = OUTER_SEED + fold
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    forbidden = panel.loc[clips, "clip"]
    fit, drift_fit, allowed = (rows.loc[~rows["participant"].isin(group) & ~rows["clip"].isin(forbidden)]
                               for rows in (original, donors, ratings))
    for rows in (fit, drift_fit, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])
    fit_all = pd.concat((fit, drift_fit))
    day_one = allowed.loc[allowed["day"].eq(1)].drop(columns="category")
    keys = {"panel": name, "fold": fold, "held_sha256": trial_digest(held),
            "holdout_mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest()}
    saved = checked_json(args.semantic / name / f"fold_{fold}" / "semantic-residual.json", semantic_hash)
    if (any(proof[key] != value or saved["identity"][key] != value for key, value in keys.items())
            or saved["identity"]["fit_sha256"] != trial_digest(fit_all)):
        raise ValueError("The recovered semantic forecasts must score the original held trials.")
    identity = {**config, **keys, "waveform_fit_sha256": trial_digest(fit), "drift_fit_sha256": trial_digest(drift_fit),
                "day_one_sha256": ratings_digest(day_one), "category_ratings_sha256": ratings_digest(allowed),
                "semantic_checkpoint_sha256": semantic_hash}
    relative = Path(name) / f"fold_{fold}"
    waveform_path = args.out / relative / "waveform.pt"
    waveform = predict_waveform(waveform_path, physiological, fit, held, day_one, identity, seed, args.resume)
    raw, semantic, tags = semantic_distributions(fit_all, held, catalog, embeddings)
    arrays = waveform, semantic, ordinal_median(semantic), ordinal_median(raw), tags

    category = catalog["default_emotion_label"]
    drift = fit_drift(drift_fit)
    precision = fit_precision(day_one, seed)["pooled"]
    fmt = fit_formats(day_one, category, seed)
    _, fusion = fit_fusion(features, fit, held, day_one, seed)
    _, canonical = fit_canonical(features, fit, held, day_one, fusion)
    _, episodic = fit_episodic(features, fit, held, day_one, fusion, canonical)
    _, tuned = tuned_head(features, fit, held, day_one, category, fusion, canonical, episodic["heads"][MEDIAN], seed)
    encoders, state = fit_restricted(features, fit, held, day_one, category, fusion, canonical, tuned, seed)
    fitted = drift, precision, fmt, estimate_variances(allowed), encoders

    stored = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    pointer = people = 0
    baseline = saved["forecasts"][REFERENCE]
    for _, member in held.groupby("participant", sort=False):
        early, late = later_queries(member)
        if late.empty:
            continue
        span = slice(pointer, pointer + len(late))
        predict_episode(held, early, late, member["onset"].min(), arrays, fitted, baseline, span, stored, scores)
        pointer = span.stop
        people += 1
    if (pointer != proof["queries"] or people != proof["people"] or stored[REFERENCE] != baseline):
        raise ValueError("Every rating budget must match the verified later queries.")
    path = args.out / relative / "best-arousal.json"
    save_or_verify(path, {"identity": identity, "waveform_sha256": file_hash(waveform_path), "drift": drift,
                          "precision": precision, "rating_format": fmt, "projection": state, "variance_selection": tuned,
                          "forecasts": stored}, args.resume)
    proof = {**keys, "queries": pointer, "restricted": state["use_supervised"], "checkpoint_sha256": file_hash(path)}
    emit("best_arousal_fold", **proof)
    return proof


def main():
    args = parse_args()
    torch.set_num_threads(1)
    original, features, proof, sources = load_sources(args)
    extra, _, _, expansion = load_expansion(args, sources, original)
    extra.index += len(original)
    labels = args.data[0] / LABELS
    labels_hash = file_hash(labels)
    waveforms, wave_hashes = load_waveforms(args, original, sources, labels_hash)
    catalog = load_catalog(labels)
    ratings = load_labels(labels).rename(columns={"participant_id": "participant", "video": "clip", "rating_arousal": "arousal"})
    ratings = ratings.loc[ratings["day"].isin((1, 2))]
    ratings = ratings.assign(category=catalog["default_emotion_label"].reindex(ratings["clip"]).to_numpy())
    if ratings["category"].isna().any():
        raise ValueError("Official ratings must have a predefined clip category.")
    semantic_path = args.semantic / "results.json"
    report = json.loads(semantic_path.read_text())
    theme_path = args.semantic / "theme-embeddings.npz"
    if file_hash(theme_path) != report["configuration"]["themes_sha256"]:
        raise ValueError("The semantic stage must supply its verified theme embeddings.")
    embeddings, theme_hash = theme_vectors(args.clip_model, theme_path, catalog, labels_hash)
    config = {"sources": sources, "expansion": expansion, "themes_sha256": theme_hash, "budgets": list(BUDGETS),
              "fixed_benchmark_ratings": SHOTS}
    if any(report["configuration"][key] != value for key, value in config.items()):
        raise ValueError("The semantic stage must use the same verified data and rating budgets.")
    config.update(wave_hashes, semantic_report_sha256=file_hash(semantic_path), epochs=EPOCHS,
                  torch_version=str(torch.__version__), sklearn_version=sklearn.__version__, version=1)
    index = {(row["panel"], row["fold"]): row["checkpoint_sha256"] for row in report["fold_audit"]}
    if index.keys() != proof.keys():
        raise ValueError("Prepare the full semantic run before rebuilding the best pipeline.")
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds = []
    for name, panel in original.groupby("panel", sort=False):
        for fold, group in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                folds.append(replay_fold(args, original, extra, features, waveforms, ratings, catalog, embeddings,
                                         panel, group, fold, proof[key], index[key], config, scores))
    frames = {arm: [pd.DataFrame(rows) for rows in budgets] for arm, budgets in scores.items()}
    metrics = {str(n): {f"{arm}_vs_{ref}": paired_results(frames[ref][n], frames[arm][n])
                       for ref, arm in PAIRS} for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f"{SELECTED}_vs_{REFERENCE}"]
        if len(folds) != 20 or (six["people"], six["trials"], six["non_tied_distinct_clip_pairs"]) != (77, 341, 793):
            raise ValueError("The complete replay must score the registered twenty joint folds.")
    filename = "results.json" if args.panel is None else f"smoke-{args.panel}-{args.fold}.json"
    save_or_verify(args.out / filename, {"configuration": config, "fold_audit": folds, "budget_metrics": metrics}, args.resume)


if __name__ == "__main__":
    main()
