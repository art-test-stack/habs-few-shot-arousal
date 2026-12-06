"""Learn a personal offset from early ratings on matched held-donor forecasts."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from arousal_baseline import load_labels
from benchmark.protocol import later_queries
from compare_stimulus_encoders import paired_results
from expanded_frozen_donor_arousal import load_expansion
from benchmark.recordings import checked_json, checksum as file_hash, ratings_digest
from extract_donor_reve import LABELS
from finetune_arousal import emit, save_or_verify
from frozen_sensor_arousal import trial_digest
from matched_donor_offset import ARMS as OFFSET_ARMS, MAX_SHIFT, MEAN, PENALTY, PROFILE, fit_offsets, offset, support_profile
from matched_offset_donor_replay import PROXY_PENALTY_INDEX, donor_predictions
from nested_median_penalty import PENALTIES
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from pooled_reve_meta_arousal import SHOTS, participant_groups
from replay_best_arousal import load_waveforms
from restricted_supervised_encoder import SELECTED
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_calibration import theme_vectors
from tag_sensor_arousal import load_catalog
REFERENCE = "verified_baseline"
ARMS = (REFERENCE, *OFFSET_ARMS)
COMPARISONS = ((REFERENCE, MEAN), (REFERENCE, PROFILE), (MEAN, PROFILE))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    needed = ("reve", "timestral", "provenance", "roster", "donors", "extra-reve", "extra-timestral",
              "clip-model", "semantic", "onset", "end", "best", "cold-support", "out")
    for arg in needed:
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--fold", type=int, choices=range(1, OUTER_FOLDS + 1))
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(smoke_donors=None)
    args = parser.parse_args()
    if tuple(path.name for path in args.data) != PANELS:
        parser.error("Pass all four original data panels in order.")
    if (args.panel is None) != (args.fold is None):
        parser.error("Choose an original panel and fold together for a smoke run.")
    return args


def replay_fold(args, original, extra, features, signals, ratings, catalog, embeddings, panel, group, fold,
                proof, baseline, cold_checkpoint, config, scores):
    name = panel["panel"].iloc[0]
    key = Path(name) / f"fold_{fold}"
    seed = OUTER_SEED + fold
    reference = checked_json(args.best / key / "best-arousal.json", baseline)
    cold = checked_json(args.cold_support / key / "monotone-calibration-arousal.json", cold_checkpoint)
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    forbidden = panel.loc[clips, "clip"]
    keys = {"panel": name, "fold": fold, "held_sha256": trial_digest(held),
            "holdout_mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest()}
    if (any(proof[key] != value or reference["identity"][key] != value or cold["identity"][key] != value
            for key, value in keys.items()) or cold["identity"]["best_checkpoint_sha256"] != baseline
            or cold["forecasts"][REFERENCE] != reference["forecasts"][SELECTED]):
        raise ValueError("Both models must score the original joint holdout.")
    fit, donors, allowed = (rows.loc[~rows["participant"].isin(group) & ~rows["clip"].isin(forbidden)]
                            for rows in (original, extra, ratings))
    for rows in (fit, donors, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])
    day_one = allowed.loc[allowed["day"].eq(1)].drop(columns="category")
    hashes = {"waveform_fit_sha256": trial_digest(fit), "drift_fit_sha256": trial_digest(donors),
              "day_one_sha256": ratings_digest(day_one), "category_ratings_sha256": ratings_digest(allowed)}
    if any(reference["identity"][key] != value for key, value in hashes.items()):
        raise ValueError("Use the same donor fitting rosters as the verified baseline.")
    identity = {**config, **keys, **hashes, "best_checkpoint_sha256": baseline, "cold_checkpoint_sha256": cold_checkpoint}
    episodes, audit = donor_predictions(args.out / key, args.resume, fit, donors, allowed, features, signals,
                                        catalog, embeddings, reference, seed, identity)
    tracks = fit_offsets(original, episodes, BUDGETS)
    cold_map = {row["participant"]: row["scores"] for row in cold["cold_support"]}
    forecasts = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    deltas = {arm: [[] for _ in BUDGETS] for arm in OFFSET_ARMS}
    position = people = pairs = 0
    for person, member in held.groupby("participant", sort=False):
        support, query = later_queries(member)
        if query.empty:
            continue
        x = np.asarray(cold_map[person])
        values, times = support["arousal"].to_numpy(), support["onset"].to_numpy()
        if len(x) != len(support):
            raise ValueError("Use cold predictions for the exact twelve original early clips.")
        span = slice(position, position + len(query))
        for n in BUDGETS:
            base = np.asarray(reference["forecasts"][SELECTED][n][span])
            forecasts[REFERENCE][n].extend(base.tolist())
            scores[REFERENCE][n].append(score_participant(query, base))
            design = support_profile(x[:n], values[:n], times[:n]) if n else np.empty(0)
            for arm in OFFSET_ARMS:
                change = offset(tracks[n][arm], design)
                predict = (base + change).clip(1., 9.)
                forecasts[arm][n].extend(predict.tolist())
                scores[arm][n].append(score_participant(query, predict))
                deltas[arm][n].append(change)
        position = span.stop
        people += 1
        pairs += scores[REFERENCE][0][-1]["pairs"]
    if (people, position, pairs) != (proof["people"], proof["queries"], proof["ranking_pairs"]):
        raise ValueError("Every rating budget must score the original later trials.")
    if forecasts[REFERENCE] != reference["forecasts"][SELECTED]:
        raise ValueError("The complete verified baseline must match at every count.")
    path = args.out / key / "matched-offset-arousal.json"
    save_or_verify(path, {"identity": identity, "inner_folds": audit, "offset_coefficients": tracks,
                          "held_offset": deltas, "forecasts": forecasts}, args.resume)
    summary = {"panel": name, "fold": fold, "queries": position, "people": people,
               "inner_people": len(episodes), "inner_queries": sum(receipt["queries"] for receipt in audit),
               "six_mean_absolute_offset": float(np.mean(abs(np.array(deltas[PROFILE][SHOTS])))),
               "checkpoint_sha256": file_hash(path)}
    emit("matched_offset_fold", **summary)
    return summary


def main():
    args = parse_args()
    torch.set_num_threads(1)
    original, features, proof, sources = load_sources(args)
    extra, _, _, expansion = load_expansion(args, sources, original)
    extra.index += len(original)
    labels = args.data[0] / LABELS
    label_hash = file_hash(labels)
    signals, waveform = load_waveforms(args, original, sources, label_hash)
    catalog = load_catalog(labels)
    ratings = load_labels(labels).rename(columns={"participant_id": "participant", "video": "clip",
                                                  "rating_arousal": "arousal"})
    ratings = ratings.loc[ratings["day"].isin((1, 2))]
    ratings = ratings.assign(category=catalog["default_emotion_label"].reindex(ratings["clip"]).to_numpy())
    theme_path = args.semantic / "theme-embeddings.npz"
    themes, theme_hash = theme_vectors(args.clip_model, theme_path, catalog, label_hash)
    best_path, cold_path = (root / "results.json" for root in (args.best, args.cold_support))
    best, cold = (json.loads(path.read_text()) for path in (best_path, cold_path))
    expected = {**waveform, "sources": sources, "expansion": expansion, "themes_sha256": theme_hash,
                "semantic_report_sha256": file_hash(args.semantic / "results.json"),
                "budgets": list(BUDGETS), "fixed_benchmark_ratings": SHOTS}
    if (any(report["configuration"][key] != value for report in (best, cold) for key, value in expected.items())
            or cold["configuration"]["best_report_sha256"] != file_hash(best_path)):
        raise ValueError("Replay the verified baseline and its matching cold-support forecasts first.")
    config = {**expected, "best_report_sha256": file_hash(best_path), "cold_report_sha256": file_hash(cold_path),
              "fixed_projection_penalty": PENALTIES[PROXY_PENALTY_INDEX], "offset_penalty": PENALTY,
              "max_shift": MAX_SHIFT, "version": 1}
    keys = [{(row["panel"], row["fold"]): row["checkpoint_sha256"] for row in report["fold_audit"]}
            for report in (best, cold)]
    if any(index.keys() != proof.keys() for index in keys):
        raise ValueError("Both baseline sources must cover all original folds.")
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds = []
    for name, panel in original.groupby("panel", sort=False):
        for fold, group in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                folds.append(replay_fold(args, original, extra, features, signals, ratings, catalog, themes, panel,
                                         group, fold, proof[key], keys[0][key], keys[1][key], config, scores))
    frames = {arm: [pd.DataFrame(people) for people in results] for arm, results in scores.items()}
    metrics = {str(n): {f"{arm}_vs_{ref}": paired_results(frames[ref][n], frames[arm][n]) for ref, arm in COMPARISONS}
               for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f"{PROFILE}_vs_{REFERENCE}"]
        counts = len(folds), six["people"], six["trials"], six["non_tied_distinct_clip_pairs"]
        if counts != (20, 77, 341, 793) or sum(row["inner_queries"] for row in folds) != 5987:
            raise ValueError("Score all twenty original joint holdout folds and their original inner trials.")
    output = "results.json" if args.panel is None else f"smoke-{args.panel}-{args.fold}.json"
    save_or_verify(args.out / output, {"configuration": config, "fold_audit": folds, "budget_metrics": metrics}, args.resume)


if __name__ == "__main__":
    main()
