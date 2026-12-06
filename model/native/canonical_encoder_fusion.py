"""Align frozen REVE and Timestral features using donor-only canonical correlation."""

import numpy as np
import pandas as pd
from scipy.linalg import solve
from frozen_encoder_fusion import FUSED, PENALTY, WIDTH
from raw_sensor_residual_arousal import training_residuals
from verify_frozen_encoder_inputs import ENCODERS
CONSENSUS, DIFFERENCE, MIXED = "encoder_consensus", "encoder_difference", "encoder_consensus_and_difference"
REGULARIZATION = .1


def whitening(matrix, weight):
    gram = (matrix.T * weight) @ matrix
    values, basis = np.linalg.eigh(gram + REGULARIZATION * np.eye(matrix.shape[1]))
    return (basis / np.sqrt(values)) @ basis.T


def aligned_views(views, weight):
    reve, timestral = views
    a, b = [whitening(train, weight) for train, _ in views]
    cross = ((reve[0] @ a).T * weight) @ (timestral[0] @ b)
    u, correlations, vt = np.linalg.svd(cross, full_matrices=False)
    rotations = (a @ u, b @ vt.T)
    aligned, scales = [], []
    for (train, test), rotation in zip(views, rotations, strict=True):
        x = train @ rotation
        scale = np.maximum(1e-8, np.sqrt(np.average(x ** 2, axis=0, weights=weight)))
        aligned.append((x / scale, (test @ rotation) / scale))
        scales.append(scale.tolist())
    return aligned, {"rotations": [rotation.tolist() for rotation in rotations], "view_scales": scales,
                     "regularized_correlations": correlations.tolist()}


def representations(aligned, weight):
    reve, timestral = aligned
    frames = {
        CONSENSUS: tuple((a + b) / 2. for a, b in zip(reve, timestral, strict=True)),
        DIFFERENCE: tuple((a - b) / 2. for a, b in zip(reve, timestral, strict=True)),
    }
    scales = {}
    for arm, (train, test) in frames.items():
        scale = np.maximum(1e-8, np.sqrt(np.average(train ** 2, axis=0, weights=weight)))
        frames[arm] = (train / scale, test / scale)
        scales[arm] = scale.tolist()
    frames[MIXED] = tuple(np.column_stack((a[:, :WIDTH // 2], b[:, :WIDTH // 2]))
                          for a, b in zip(frames[CONSENSUS], frames[DIFFERENCE], strict=True))
    return frames, scales


def fit_canonical(features, fit, held, peers, frozen):
    groups = tuple(fit.groupby("participant", sort=False).indices.values())
    weight = 1. / (fit.groupby("participant")["clip"].transform("size").to_numpy() * len(groups))
    y = pd.Series(training_residuals(fit, peers))
    y -= y.groupby(fit["participant"].to_numpy(), sort=False).transform("mean")
    views = []
    for name in ENCODERS:
        matrix = features[name]
        train = matrix[fit.index].astype(float)
        for loc in groups:
            train[loc] -= train[loc].mean(axis=0)
        state = frozen["representations"][name]
        center, directions, scale = (np.asarray(state[key]) for key in ("center", "directions", "scale"))
        views.append(((train @ directions.T) / scale, ((matrix[held.index] - center) @ directions.T) / scale))
    aligned, state = aligned_views(views, weight)
    designs, scales = representations(aligned, weight)
    base = np.column_stack([test[:, :WIDTH // 2] for _, test in views])
    predictions, heads = {FUSED: base @ np.asarray(frozen["heads"][FUSED])}, {}
    for arm, (train, test) in designs.items():
        beta = solve((train.T * weight) @ train + PENALTY * np.eye(WIDTH), train.T @ (weight * y), assume_a="pos")
        predictions[arm] = test @ beta
        heads[arm] = beta.tolist()
    return predictions, {**state, "scales": scales, "heads": heads}
