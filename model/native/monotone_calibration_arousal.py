"""Fit an order-preserving arousal scale on the original early-rating prefixes."""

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
from canonical_encoder_fusion import fit_canonical
from compare_stimulus_encoders import paired_results
from expanded_frozen_donor_arousal import load_expansion
from benchmark.recordings import checked_json, checksum as file_hash, ratings_digest
from extract_donor_reve import LABELS
from finetune_arousal import emit, save_or_verify
from frozen_encoder_fusion import fit_fusion
from frozen_sensor_arousal import trial_digest
from median_fusion_arousal import ordinal_median
from monotone_calibration import (
    ARMS as WARP_ARMS, ASYMMETRIC, MARGIN, POWERS, PRIOR_WIDTH, SYMMETRIC, apply_warp, fit_warp, hindsight_mae,
)
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from personal_latent_adapter import frozen_features
from pooled_reve_meta_arousal import SHOTS, participant_groups
from raw_sensor_residual_arousal import CORRECTION, training_residuals
from replay_best_arousal import load_waveforms, predict_waveform, time_update
from restricted_supervised_encoder import SELECTED, restricted_features
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_calibration import semantic_cdf, theme_vectors
from tag_sensor_arousal import load_catalog
from waveform_ordinal_update_arousal import odds_median
REFERENCE = "verified_baseline"
ARMS = (REFERENCE, *WARP_ARMS)
PAIRS = ((REFERENCE, SYMMETRIC), (REFERENCE, ASYMMETRIC), (SYMMETRIC, ASYMMETRIC))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True)
    needed = ("reve", "timestral", "provenance", "roster", "donors", "extra-reve", "extra-timestral",
              "clip-model", "semantic", "onset", "end", "best", "out")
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


def reconstruct_zero(fold_path, reference, features, waveforms, fit, extra, held, day_one, catalog, themes, seed):
    weight_path = fold_path / "waveform.pt"
    if file_hash(weight_path) != reference["waveform_sha256"]:
        raise ValueError("The waveform parameters must match the verified baseline.")
    waveform = predict_waveform(weight_path, waveforms, fit, held, day_one, reference["identity"], seed, True)
    semantic, _ = semantic_cdf(pd.concat((fit, extra)), held, catalog, themes)
    cold = ordinal_median(semantic)
    odds = odds_median(semantic, cold, CORRECTION * waveform)
    restricted = reference["projection"]
    if restricted["use_supervised"]:
        views, _ = restricted_features(features, fit, held, training_residuals(fit, day_one), seed)
        readout = views[1] @ restricted["head"]
    else:
        _, fusion = fit_fusion(features, fit, held, day_one, seed)
        _, canonical = fit_canonical(features, fit, held, day_one, fusion)
        groups = tuple(fit.groupby("participant", sort=False).indices.values())
        _, projected = frozen_features(features, fit, held, groups, fusion, canonical)
        readout = projected @ reference["variance_selection"]["head"]
    return odds, readout


def replay_fold(args, original, extra, features, waveforms, ratings, catalog, themes, panel, group, fold, proof,
                baseline, config, scores, bounds):
    name = panel["panel"].iloc[0]
    relative = Path(name) / f"fold_{fold}"
    fold_path = args.best / relative
    reference = checked_json(fold_path / "best-arousal.json", baseline)
    seed = OUTER_SEED + fold
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    forbidden = panel.loc[clips, "clip"]
    keys = {"panel": name, "fold": fold, "held_sha256": trial_digest(held),
            "holdout_mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest()}
    if any(proof[key] != value or reference["identity"][key] != value for key, value in keys.items()):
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
    odds, readout = reconstruct_zero(fold_path, reference, features, waveforms, fit, donors, held, day_one,
                                     catalog, themes, seed)
    forecast = reference["forecasts"][SELECTED]
    noise = float(reference["variance_selection"]["inner_mae"][1])
    stored = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    position = people = pairs = 0
    zero_receipts, maps = [], []
    for participant, member in held.groupby("participant", sort=False):
        early, late = later_queries(member)
        if late.empty:
            continue
        indices = held.index.get_indexer(member.index)
        clock = member["onset"].to_numpy()
        empty = np.empty(0)
        correction = time_update(empty, empty, clock, clock.min(), empty, reference["drift"])
        zero = ((odds[indices] + correction).clip(1., 9.) + CORRECTION * readout[indices]).clip(1., 9.)
        support, query = (member.index.get_indexer(rows.index) for rows in (early, late))
        span = slice(position, position + len(query))
        np.testing.assert_allclose(zero[query], forecast[0][span], atol=1e-10, rtol=0,
                                   err_msg="The cold model must replay on the original later queries before extending it.")
        support_scores, early_ratings = zero[support], early["arousal"].to_numpy()
        zero_receipts.append({"participant": participant, "scores": support_scores.tolist()})
        models = []
        for n in BUDGETS:
            base = np.asarray(forecast[n][span])
            gains, anchor = fit_warp(support_scores[:n], early_ratings[:n], noise)
            models.append({"powers": gains, "anchor": anchor})
            reference_score = score_participant(late, base)
            scores[REFERENCE][n].append(reference_score)
            stored[REFERENCE][n].extend(base.tolist())
            for arm in WARP_ARMS:
                updated = apply_warp(base, anchor, gains[arm])
                score = score_participant(late, updated)
                if score["pairs"] and score["concordance"] != reference_score["concordance"]:
                    raise ValueError("The bounded monotone map must preserve within-person ordering.")
                scores[arm][n].append(score)
                stored[arm][n].extend(updated.tolist())
            bounds[n].append(hindsight_mae(base, late["arousal"].to_numpy()))
        maps.append(models)
        position = span.stop
        people += 1
        pairs += reference_score["pairs"]
    if (people, position, pairs) != (proof["people"], proof["queries"], proof["ranking_pairs"]):
        raise ValueError("Every rating budget must score the original later trials.")
    if stored[REFERENCE] != forecast:
        raise ValueError("The complete verified baseline must match at every count.")
    path = args.out / relative / "monotone-calibration-arousal.json"
    identity = {**config, **keys, **hashes, "best_checkpoint_sha256": baseline}
    save_or_verify(path, {"identity": identity, "proxy_noise": noise, "cold_support": zero_receipts,
                          "maps": maps, "forecasts": stored}, args.resume)
    summary = {"panel": name, "fold": fold, "queries": position, "people": people,
               "checkpoint_sha256": file_hash(path)}
    emit("monotone_calibration_fold", **summary)
    return summary


def main():
    args = parse_args()
    torch.set_num_threads(1)
    original, features, proof, sources = load_sources(args)
    extra, _, _, expansion = load_expansion(args, sources, original)
    extra.index += len(original)
    labels = args.data[0] / LABELS
    waveforms, waveform_sources = load_waveforms(args, original, sources, file_hash(labels))
    catalog = load_catalog(labels)
    ratings = load_labels(labels).rename(columns={"participant_id": "participant", "video": "clip",
                                                  "rating_arousal": "arousal"})
    ratings = ratings.loc[ratings["day"].isin((1, 2))]
    ratings = ratings.assign(category=catalog["default_emotion_label"].reindex(ratings["clip"]).to_numpy())
    theme_path = args.semantic / "theme-embeddings.npz"
    themes, theme_hash = theme_vectors(args.clip_model, theme_path, catalog, file_hash(labels))
    best_path = args.best / "results.json"
    best = json.loads(best_path.read_text())
    expected = {**waveform_sources, "sources": sources, "expansion": expansion, "themes_sha256": theme_hash,
                "semantic_report_sha256": file_hash(args.semantic / "results.json"),
                "budgets": list(BUDGETS), "fixed_benchmark_ratings": SHOTS}
    if any(best["configuration"][key] != value for key, value in expected.items()):
        raise ValueError("Replay the verified best baseline with the original input sources first.")
    config = {**expected, "best_report_sha256": file_hash(best_path), "prior_width": PRIOR_WIDTH,
              "powers": POWERS.tolist(), "anchor_margin": MARGIN, "version": 1}
    index = {(row["panel"], row["fold"]): row["checkpoint_sha256"] for row in best["fold_audit"]}
    if index.keys() != proof.keys():
        raise ValueError("The archived baseline must contain all original folds.")
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds, bounds = [], [[] for _ in BUDGETS]
    for name, panel in original.groupby("panel", sort=False):
        for fold, group in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                folds.append(replay_fold(args, original, extra, features, waveforms, ratings, catalog, themes, panel,
                                         group, fold, proof[key], index[key], config, scores, bounds))
    frames = {arm: [pd.DataFrame(people) for people in results] for arm, results in scores.items()}
    metrics = {str(n): {f"{arm}_vs_{ref}": paired_results(frames[ref][n], frames[arm][n]) for ref, arm in PAIRS}
               for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f"{ASYMMETRIC}_vs_{REFERENCE}"]
        if len(folds) != 20 or (six["people"], six["trials"], six["non_tied_distinct_clip_pairs"]) != (77, 341, 793):
            raise ValueError("Score all twenty original joint holdout folds.")
    output = "results.json" if args.panel is None else f"smoke-{args.panel}-{args.fold}.json"
    diagnosis = {str(n): dict(zip(("best_offset_mae", "best_monotone_mae"), np.mean(errors, axis=0).tolist(), strict=True))
                 for n, errors in enumerate(bounds)}
    save_or_verify(args.out / output, {"configuration": config, "fold_audit": folds, "budget_metrics": metrics,
                                        "hindsight_query_label_diagnostic": diagnosis}, args.resume)


if __name__ == "__main__":
    main()
