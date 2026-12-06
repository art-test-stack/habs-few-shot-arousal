"""Fit PLS inside a donor PCA subspace and select it inside joint donor folds."""

from hashlib import sha256
import numpy as np
import pandas as pd
from sklearn.utils.extmath import randomized_svd
from benchmark.protocol import joint_masks
from benchmark.protocol import later_queries
from canonical_encoder_fusion import MIXED, aligned_views, representations
from episodic_median_head import MEDIAN, donor_episodes
from frozen_encoder_fusion import WIDTH
from frozen_sensor_arousal import trial_digest
from nested_median_penalty import INNER_FOLDS, INNER_SEED_OFFSET, PENALTIES, TUNED, donor_head, tag_forecast
from personal_latent_adapter import frozen_features
from pooled_reve_meta_arousal import OFFSET_SHRINKAGE, SHOTS
from raw_sensor_residual_arousal import CORRECTION, training_residuals
from reve_increment_arousal import check_joint_holdout
from supervised_encoder_directions import pls_directions
from verify_frozen_encoder_inputs import ENCODERS
SUBSPACE_WIDTH = 32
SUPERVISED_WIDTH = 4
RESTRICTED = "restricted_supervised_encoder"
SELECTED = "donor_selected_encoder"


def restricted_features(features, fit, held, target, seed):
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    weights = 1. / (fit.groupby("participant")["clip"].transform("size").to_numpy() * len(groups))
    views, projections = [], {}
    for name in ENCODERS:
        matrix = features[name]
        train = matrix[fit.index].astype(float)
        center = np.average(train, axis=0, weights=weights)
        for rows in groups:
            train[rows] -= train[rows].mean(axis=0)
        _, _, basis = randomized_svd(train, n_components=SUBSPACE_WIDTH, n_iter=4, random_state=seed)
        axes = train @ basis.T
        scale = np.maximum(1e-8, np.sqrt(np.average(axes ** 2, axis=0, weights=weights)))
        design, ratings, episode_weights, _ = donor_episodes(fit, axes / scale, target)
        supervised = pls_directions(design[MEDIAN], ratings[MEDIAN], episode_weights, SUPERVISED_WIDTH)
        orthogonal, _ = np.linalg.qr(supervised, mode="reduced")
        complement = np.eye(SUBSPACE_WIDTH) - orthogonal @ orthogonal.T
        _, axes_by_variance = np.linalg.eigh((complement * scale ** 2) @ complement)
        remaining = axes_by_variance[:, -(WIDTH - SUPERVISED_WIDTH):][:, ::-1]
        rotation = np.column_stack((supervised, remaining))
        direction = basis.T @ (rotation / scale[:, None])
        projected = train @ direction
        spread = np.maximum(1e-8, np.sqrt(np.average(projected ** 2, axis=0, weights=weights)))
        test = (matrix[held.index] - center) @ direction
        views.append((projected / spread, test / spread))
        projections[name] = {"center": center.tolist(), "directions": direction.T.tolist(), "scale": spread.tolist()}
    aligned, alignment = aligned_views(views, weights)
    spaces, scales = representations(aligned, weights)
    return spaces[MIXED], {"projections": projections, "alignment": alignment, "scales": scales}


def evaluate_restricted(features, outer, peers, catalog, group, seed, original):
    who, clips = joint_masks(outer, group, np.random.default_rng(seed))
    fit = outer.loc[~who & ~clips]
    held = outer.loc[who].assign(held_clip=clips[who])
    forbidden = outer.loc[clips, "clip"]
    allowed = peers.loc[~peers["participant"].isin(group) & ~peers["clip"].isin(forbidden)]
    for rows in (fit, allowed):
        check_joint_holdout(rows, held.loc[held["held_clip"]])
    identity = {"seed": seed, "fit_sha256": trial_digest(fit), "held_sha256": trial_digest(held),
                "mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest(),
                "peer_sha256": sha256(pd.util.hash_pandas_object(allowed, index=False).to_numpy()).hexdigest()}
    if any(original[key] != value for key, value in identity.items()):
        raise ValueError("Both projection families must use identical inner joint donor folds.")
    target = training_residuals(fit, allowed)
    (train, test), _ = restricted_features(features, fit, held, target, seed)
    design, labels, weight, _ = donor_episodes(fit, train, target)
    heads = np.column_stack([donor_head(design, labels, weight, alpha) for alpha in PENALTIES])
    cold = tag_forecast(allowed, held, catalog)
    errors, forecasts = [], []
    archived = np.asarray(original["forecasts"])
    if archived.shape != (original["queries"], len(PENALTIES)) or not np.isfinite(archived).all():
        raise ValueError("Every inner query needs a forecast for each original penalty.")
    pointer = 0
    for _, member in held.groupby("participant", sort=False):
        support, query = later_queries(member)
        if query.empty:
            continue
        s = held.index.get_indexer(support.index[:SHOTS])
        q = held.index.get_indexer(query.index)
        base = cold[q] + OFFSET_SHRINKAGE * (support["arousal"].to_numpy()[:SHOTS] - cold[s]).mean()
        predictions = (base[:, None] + CORRECTION * (test[q] - test[s].mean(axis=0)) @ heads).clip(1., 9.)
        end = pointer + len(query)
        compared = np.stack((archived[pointer:end], predictions), axis=1)
        errors.append(np.mean(abs(query["arousal"].to_numpy()[:, None, None] - compared), axis=0))
        forecasts.extend(predictions.tolist())
        pointer = end
    if len(errors) != original["people"] or pointer != original["queries"]:
        raise ValueError("Inner model selection must score exactly the original validation queries.")
    return np.asarray(errors), {**identity, "people": len(errors), "queries": pointer,
                               "heads": heads.T.tolist(), "forecasts": forecasts}


def fit_restricted(features, fit, held, peers, catalog, fusion, canonical, original, seed):
    inner_seed = seed + INNER_SEED_OFFSET
    people = sorted(fit["participant"].unique())
    assignments = np.array_split(np.random.default_rng(inner_seed).permutation(people), INNER_FOLDS)
    inner = [evaluate_restricted(features, fit, peers, catalog, group, inner_seed + step, saved)
             for step, (group, saved) in enumerate(zip(assignments, original["inner_folds"], strict=True), 1)]
    errors = np.concatenate([error for error, _ in inner]).mean(axis=0)
    if not np.array_equal(errors[0], original["inner_mae"]):
        raise ValueError("Donor selection must reproduce the archived variance-based validation losses.")
    penalty = PENALTIES[int(np.argmin(errors[1]))]
    use_supervised = bool(errors[1].min() < errors[0].min())
    target = training_residuals(fit, peers)
    (train, test), state = restricted_features(features, fit, held, target, seed)
    design, labels, weight, donors = donor_episodes(fit, train, target)
    head = donor_head(design, labels, weight, penalty)
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    _, reference = frozen_features(features, fit, held, groups, fusion, canonical)
    pca, pls = reference @ np.asarray(original["head"]), test @ head
    return {TUNED: pca, RESTRICTED: pls, SELECTED: pls if use_supervised else pca}, {
        **state, "head": head.tolist(), "selected_penalty": penalty, "use_supervised": use_supervised,
        "inner_mae": {TUNED: errors[0].tolist(), RESTRICTED: errors[1].tolist()},
        "inner_folds": [record for _, record in inner], "training_episodes": donors, "training_queries": len(weight),
    }
