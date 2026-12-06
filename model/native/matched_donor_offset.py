"""Fit remaining personal arousal offsets on donor episodes from the matched backbone."""

import numpy as np
from sklearn.linear_model import QuantileRegressor
MEAN, PROFILE = "matched_mean_offset", "matched_profile_offset"
ARMS = (MEAN, PROFILE)
PENALTY = .05
MAX_SHIFT = .75


def support_profile(cold, scores, onset):
    residual = scores - cold
    mean = residual.mean()
    centered = residual - mean
    centered_cold = cold - cold.mean()
    time = (onset - onset.mean()) / 60.
    return np.array([1., mean, np.median(residual) - mean,
                     (centered @ centered_cold) / (centered_cold @ centered_cold + 1.),
                     (centered @ time) / (time @ time + 1.),
                     np.mean((scores == 1) | (scores == 9))])


def fit_offsets(staged, episodes, budgets):
    tracks = []
    for n in budgets:
        if not n:
            tracks.append({arm: [] for arm in ARMS})
            continue
        x, y, weights = [], [], []
        for item in episodes:
            early = staged.loc[item["support"][:n]]
            target = staged.loc[item["query"], "arousal"].to_numpy()
            shape = support_profile(np.asarray(item["cold_support"][:n]), early["arousal"].to_numpy(),
                                    early["onset"].to_numpy())
            x.extend(np.tile(shape, (len(target), 1)))
            y.extend(target - item["forecasts"][n])
            weights.extend(np.full(len(target), 1. / len(target)))
        x, y, weights = np.asarray(x), np.asarray(y), np.asarray(weights)
        scale = np.sqrt(np.average(x * x, axis=0, weights=weights)).clip(.02)
        fits = {}
        for arm, width in ((MEAN, 2), (PROFILE, x.shape[1])):
            head = QuantileRegressor(alpha=PENALTY, fit_intercept=False).fit(x[:, :width] / scale[:width], y,
                                                                           sample_weight=weights)
            fits[arm] = (head.coef_ / scale[:width]).tolist()
        tracks.append(fits)
    return tracks


def offset(track, features):
    return float(np.clip(features[:len(track)] @ track, -MAX_SHIFT, MAX_SHIFT)) if track else 0.
