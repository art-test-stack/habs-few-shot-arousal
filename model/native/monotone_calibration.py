"""Recalibrate rating magnitudes while retaining the participant's forecast order."""

import numpy as np
from scipy.special import softmax
SYMMETRIC, ASYMMETRIC = "shared_power", "separate_tail_powers"
ARMS = (SYMMETRIC, ASYMMETRIC)
POWERS = np.linspace(.4, 1.6, num=25)
PRIOR_WIDTH = .3
MARGIN = .25


def warp(scores, anchor, powers):
    range_ = np.where(scores < anchor, anchor - 1., 9. - anchor)
    proportion = (abs(scores - anchor) / range_).clip(0., 1.)
    return anchor + np.sign(scores - anchor) * range_ * proportion ** powers


def fit_warp(scores, ratings, noise):
    """Learn a monotonic map from observed early labels and matching cold scores."""
    if len(ratings) < 2:
        return {arm: [1., 1.] for arm in ARMS}, 5.
    anchor = float(np.clip(np.median(ratings), 1. + MARGIN, 9. - MARGIN))
    aligned = np.clip(scores + np.median(ratings - scores), 1., 9.)
    absolute_error = abs(warp(aligned[:, None], anchor, POWERS) - ratings[:, None])
    prior = -.5 * ((POWERS - 1.) / PRIOR_WIDTH) ** 2
    left = aligned < anchor
    lower, upper = [absolute_error[mask].sum(axis=0) / noise for mask in (left, ~left)]
    pooled = float(softmax(prior - lower - upper) @ POWERS)
    return {SYMMETRIC: [pooled, pooled],
            ASYMMETRIC: [float(softmax(prior - loss) @ POWERS) for loss in (lower, upper)]}, anchor


def apply_warp(forecast, anchor, gains):
    if gains == [1., 1.]:
        return forecast
    return warp(forecast, anchor, np.where(forecast < anchor, *gains))


def hindsight_mae(prediction, truth):
    """Best location or monotone fit on the queried labels, for diagnosis only."""
    shifts = np.concatenate((truth - prediction, 1. - prediction, 9. - prediction))
    offset = abs((prediction + shifts[:, None]).clip(1., 9.) - truth).mean(axis=1).min()
    levels = np.unique(truth)
    best = np.zeros(len(levels))
    for location in np.unique(prediction):
        losses = abs(truth[prediction == location, None] - levels).sum(axis=0)
        best = losses + np.minimum.accumulate(best)
    return float(offset), float(best.min() / len(truth))
