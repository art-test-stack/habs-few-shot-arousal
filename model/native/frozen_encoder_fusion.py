"""Fit equal-width REVE, Timestral and combined readouts."""

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.utils.extmath import randomized_svd
from raw_sensor_residual_arousal import training_residuals
from verify_frozen_encoder_inputs import ENCODERS
REVE, TIMESTRAL, FUSED = "reve_update", "timestral_update", "reve_timestral_fusion"
WIDTH = 16
PENALTY = .25


def projected(matrix, train, held, groups, weights, seed):
    fit = matrix[train].astype(float)
    center = np.average(fit, axis=0, weights=weights)
    for ix in groups:
        fit[ix] -= fit[ix].mean(axis=0)
    _, _, directions = randomized_svd(fit, n_components=WIDTH, n_iter=4, random_state=seed)
    x = fit @ directions.T
    scale = np.maximum(1e-8, np.sqrt(np.average(x ** 2, axis=0, weights=weights)))
    state = {"center": center.tolist(), "directions": directions.tolist(), "scale": scale.tolist()}
    return x / scale, ((matrix[held] - center) @ directions.T) / scale, state


def fit_fusion(features, fit, held, peers, seed):
    donors = fit.groupby("participant", sort=False).indices.values()
    groups = tuple(donors)
    weights = 1. / (fit.groupby("participant")["clip"].transform("size").to_numpy() * len(groups))
    target = pd.Series(training_residuals(fit, peers))
    target -= target.groupby(fit["participant"].to_numpy(), sort=False).transform("mean")
    models = {name: projected(features[name], fit.index, held.index, groups, weights, seed) for name in ENCODERS}
    a, b = models["reve"], models["timestral"]
    designs = {
        REVE: a[:2],
        TIMESTRAL: b[:2],
        FUSED: tuple(np.column_stack((left[:, :WIDTH // 2], right[:, :WIDTH // 2]))
                     for left, right in zip(a[:2], b[:2], strict=True)),
    }
    predictions, heads = {}, {}
    penalty = PENALTY * np.eye(WIDTH)
    for arm, (train, test) in designs.items():
        beta = solve((train.T * weights) @ train + penalty, train.T @ (weights * target), assume_a="pos")
        predictions[arm] = test @ beta
        heads[arm] = beta.tolist()
    return predictions, {"representations": {name: output[2] for name, output in models.items()}, "heads": heads,
                         "training_people": len(groups)}
