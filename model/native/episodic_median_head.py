"""Fit pointwise and chronological episodic heads from the same donor trials."""

import numpy as np
from sklearn.linear_model import Lasso, QuantileRegressor
from canonical_encoder_fusion import MIXED
from pooled_reve_meta_arousal import SHOTS
from personal_latent_adapter import frozen_features
from raw_sensor_residual_arousal import CORRECTION, training_residuals
from benchmark.protocol import BUDGETS
POINT, SQUARED, MEDIAN = "pointwise_median", "episodic_squared", "episodic_median"
PENALTY = .025


def donor_episodes(fit, features, scores):
    """Keep distinct clips and reproduce the six-rating prefix/late-query separation."""
    matrix, outcome = {arm: [] for arm in (POINT, MEDIAN)}, {arm: [] for arm in (POINT, MEDIAN)}
    weights = []
    for _, donor in fit.groupby("participant", sort=False):
        donor = donor.sort_values("onset", kind="stable").drop_duplicates("clip")
        positions = fit.index.get_indexer(donor.index)
        if len(positions) <= BUDGETS[-1]:
            continue
        x, y = features[positions], scores[positions]
        query = slice(BUDGETS[-1], None)
        matrix[POINT].append(x[query] - x.mean(axis=0))
        outcome[POINT].append(y[query] - y.mean())
        matrix[MEDIAN].append(x[query] - x[:SHOTS].mean(axis=0))
        outcome[MEDIAN].append(y[query] - y[:SHOTS].mean())
        weights.append(np.full(len(y[query]), 1. / len(y[query])))
    if not weights:
        raise ValueError("The training split needs chronological six-rating donor episodes with later distinct clips.")
    design = {arm: CORRECTION * np.concatenate(parts) for arm, parts in matrix.items()}
    outcome = {arm: np.concatenate(parts) for arm, parts in outcome.items()}
    return design, outcome, np.concatenate(weights), len(weights)


def fit_episodic(features, fit, held, peers, fusion, canonical):
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    train, test = frozen_features(features, fit, held, groups, fusion, canonical)
    design, target, weights, donors = donor_episodes(fit, train, training_residuals(fit, peers))
    heads = {MIXED: np.asarray(canonical["heads"][MIXED])}
    for arm in (POINT, MEDIAN):
        model = QuantileRegressor(quantile=.5, alpha=PENALTY, fit_intercept=False, solver="highs")
        heads[arm] = model.fit(design[arm], target[arm], sample_weight=weights).coef_
    model = Lasso(alpha=PENALTY, fit_intercept=False, tol=1e-10, max_iter=5000)
    heads[SQUARED] = model.fit(design[MEDIAN], target[MEDIAN], sample_weight=weights).coef_
    episode_mae = {arm: float(np.average(abs(target[MEDIAN] - design[MEDIAN] @ coef), weights=weights))
                   for arm, coef in heads.items()}
    return {arm: test @ coef for arm, coef in heads.items()}, {
        "heads": {arm: coef.tolist() for arm, coef in heads.items()}, "episode_mae": episode_mae,
        "training_episodes": donors, "training_queries": len(weights),
    }
