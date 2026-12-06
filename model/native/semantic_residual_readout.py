"""Learn a physiological correction from jointly held-out donor forecasts."""

from hashlib import sha256
from itertools import product
import numpy as np
from benchmark.protocol import joint_masks
from benchmark.protocol import later_queries
from category_calibration_arousal import estimate_variances
from episodic_median_head import MEDIAN
from benchmark.recordings import ratings_digest
from frozen_sensor_arousal import trial_digest
from median_fusion_arousal import ordinal_median
from nested_median_penalty import donor_head
from pooled_reve_meta_arousal import SHOTS
from raw_sensor_residual_arousal import CORRECTION, shuffled_residuals
from reve_increment_arousal import check_joint_holdout
from semantic_residual_calibration import calibration_parts, probability_mass, semantic_cdf
GRID = np.asarray(list(product((1., .5, 1.5, 0., 2.), repeat=2)))
MULTIPLIER_PENALTY = .025
INNER_FOLDS = 2
INNER_SEED = 2417
READOUT_PENALTY = .00625
SHUFFLE_OFFSET = 7500


def fit_residual_readouts(training, ratings, catalog, embeddings, inputs, fold):
    seed = INNER_SEED + fold
    groups = np.array_split(np.random.default_rng(seed).permutation(np.sort(training["participant"].unique())), INNER_FOLDS)
    error, contrasts, outcomes, weights, query_ids, receipts = [], [], [], [], [], []
    for i, group in enumerate(groups, 1):
        who, clips = joint_masks(training, group, np.random.default_rng(seed + i))
        fit = training.iloc[~who & ~clips]
        held = training.iloc[who].assign(held_clip=clips[who])
        forbidden = training.iloc[clips]["clip"]
        allowed = ratings.loc[~ratings["participant"].isin(group) & ~ratings["clip"].isin(forbidden)]
        for rows in (fit, allowed):
            check_joint_holdout(rows, held.loc[held["held_clip"]])
        cdf, tags = semantic_cdf(fit, held, catalog, embeddings)
        cold, mass = ordinal_median(cdf), probability_mass(cdf)
        variance = estimate_variances(allowed)
        sensors = inputs[training.index.get_indexer(held.index)]
        n_people = n_queries = 0
        for _, member in held.groupby("participant", sort=False):
            early, late = later_queries(member)
            if late.empty:
                continue
            early = early.iloc[:SHOTS]
            s, q = (held.index.get_indexer(rows.index) for rows in (early, late))
            full, global_delta, local_delta = calibration_parts(mass, tags, cold, s, q, early["arousal"].to_numpy(), variance)
            y = late["arousal"].to_numpy()
            predictions = full + (GRID[:, :1] - 1) * global_delta + (GRID[:, 1:] - 1) * local_delta
            error.append(np.abs(predictions.clip(1, 9) - y).mean(axis=1))
            contrasts.append(CORRECTION * (sensors[q] - sensors[s].mean(axis=0)))
            outcomes.extend(y - full)
            weights.extend(np.full(len(q), 1. / len(q)))
            query_ids.extend(late.index)
            n_people += 1
            n_queries += len(q)
        receipts.append({"inner_fold": i, "fitting_sha256": trial_digest(fit), "held_sha256": trial_digest(held),
                         "held_clip_mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest(),
                         "prior_ratings_sha256": ratings_digest(allowed), "prior": variance,
                         "participants": n_people, "queries": n_queries})
    if not error or len(query_ids) != len(set(query_ids)):
        raise ValueError("Cross-fitted donor episodes must supply unique later query trials.")

    y = np.asarray(outcomes)
    X, w = np.concatenate(contrasts), np.asarray(weights)
    permuted, shuffled_rows = shuffled_residuals(y, training.loc[query_ids].reset_index(drop=True), seed + SHUFFLE_OFFSET)
    heads = [donor_head({MEDIAN: X}, {MEDIAN: target}, w, READOUT_PENALTY) for target in (y, permuted)]
    observed = np.stack(error).mean(axis=0)
    selected = GRID[np.argmin(observed + MULTIPLIER_PENALTY * ((GRID - 1.) ** 2).sum(axis=1))]
    state = {"parts": receipts, "participants": len(error), "queries": len(y), "mae_by_multipliers": observed.tolist(),
             "selected_multipliers": selected.tolist(), "shuffled_rows": shuffled_rows,
             "query_rows_sha256": sha256(np.asarray(query_ids, dtype=np.int64).tobytes()).hexdigest(),
             "training_targets_sha256": sha256(y.tobytes()).hexdigest(),
             "heads": [head.tolist() for head in heads]}
    return selected, heads, state
