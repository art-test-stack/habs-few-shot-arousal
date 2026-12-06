"""Select the episodic median penalty inside the training participant and clip split."""

from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.linear_model import QuantileRegressor
from benchmark.protocol import joint_masks
from benchmark.protocol import later_queries
from canonical_encoder_fusion import MIXED, aligned_views, representations
from episodic_median_head import MEDIAN, PENALTY, donor_episodes
from frozen_encoder_fusion import projected
from frozen_sensor_arousal import trial_digest
from personal_latent_adapter import frozen_features
from pooled_reve_meta_arousal import OFFSET_SHRINKAGE, SHOTS
from raw_sensor_residual_arousal import CORRECTION, training_residuals
from reve_increment_arousal import check_joint_holdout
from verify_frozen_encoder_inputs import ENCODERS
TUNED = "nested_penalty_median"
PENALTIES = (.1, PENALTY, .00625, 0.)
INNER_FOLDS = 3
INNER_SEED_OFFSET = 4000
TAG_PRIOR_CLIPS = 5.


def donor_head(design, labels, weight, penalty):
    model = QuantileRegressor(quantile=.5, alpha=penalty, fit_intercept=False, solver="highs")
    return model.fit(design[MEDIAN], labels[MEDIAN], sample_weight=weight).coef_


def inner_representation(features, fit, held, seed):
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    weight = 1. / (fit.groupby("participant")["clip"].transform("size").to_numpy() * len(groups))
    views = [projected(features[name], fit.index, held.index, groups, weight, seed)[:2] for name in ENCODERS]
    aligned, _ = aligned_views(views, weight)
    designs, _ = representations(aligned, weight)
    return designs[MIXED]


def tag_forecast(ratings, held, catalog):
    clips = ratings.groupby("clip")["arousal"].mean()
    pool = float(clips.median())
    estimate = clips.groupby(catalog.reindex(clips.index)).agg(["median", "size"])
    centers = (estimate["median"] * estimate["size"] + pool * TAG_PRIOR_CLIPS) / (estimate["size"] + TAG_PRIOR_CLIPS)
    return catalog.reindex(held["clip"]).map(centers).fillna(pool).to_numpy()


def evaluate_inner(features, outer_fit, peers, catalog, group, seed):
    who, clips = joint_masks(outer_fit, group, np.random.default_rng(seed))
    fit = outer_fit.loc[~who & ~clips]
    held = outer_fit.loc[who].assign(held_clip=clips[who])
    forbidden = outer_fit.loc[clips, "clip"]
    allowed = peers.loc[~peers["participant"].isin(group) & ~peers["clip"].isin(forbidden)]
    for rows in (fit, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])
    train, test = inner_representation(features, fit, held, seed)
    design, labels, weight, _ = donor_episodes(fit, train, training_residuals(fit, allowed))
    heads = np.column_stack([donor_head(design, labels, weight, alpha) for alpha in PENALTIES])
    cold = tag_forecast(allowed, held, catalog)
    evaluated, errors, forecast = [], [], []
    for _, member in held.groupby("participant", sort=False):
        support, query = later_queries(member)
        if query.empty:
            continue
        s = held.index.get_indexer(support.index[:SHOTS])
        q = held.index.get_indexer(query.index)
        base = cold[q] + OFFSET_SHRINKAGE * (support["arousal"].to_numpy()[:SHOTS] - cold[s]).mean()
        predictions = (base[:, None] + CORRECTION * (test[q] - test[s].mean(axis=0)) @ heads).clip(1., 9.)
        errors.append(np.mean(abs(query["arousal"].to_numpy()[:, None] - predictions), axis=0))
        forecast.extend(predictions.tolist())
        evaluated.extend(query.index.tolist())
    if not errors:
        raise ValueError("Every inner split needs eligible later queries.")
    record = {"seed": seed, "fit_sha256": trial_digest(fit), "held_sha256": trial_digest(held),
              "mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest(),
              "peer_sha256": sha256(pd.util.hash_pandas_object(allowed, index=False).to_numpy()).hexdigest(),
              "people": len(errors), "queries": len(evaluated), "heads": heads.T.tolist(),
              "forecasts": forecast}
    return np.asarray(errors), record


def tuned_head(features, fit, held, peers, catalog, fusion, canonical, original_head, seed):
    people = sorted(fit["participant"].unique())
    seed += INNER_SEED_OFFSET
    assignments = np.array_split(np.random.default_rng(seed).permutation(people), INNER_FOLDS)
    inner = [evaluate_inner(features, fit, peers, catalog, group, seed + fold)
             for fold, group in enumerate(assignments, 1)]
    losses = np.concatenate([error for error, _ in inner]).mean(axis=0)
    selected = PENALTIES[int(np.argmin(losses))]
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    train, test = frozen_features(features, fit, held, groups, fusion, canonical)
    design, labels, weight, _ = donor_episodes(fit, train, training_residuals(fit, peers))
    original = np.asarray(original_head)
    final = donor_head(design, labels, weight, selected)
    return {MEDIAN: test @ original, TUNED: test @ final}, {
        "selected_penalty": selected, "inner_mae": losses.tolist(), "head": final.tolist(),
        "inner_folds": [record for _, record in inner],
    }
