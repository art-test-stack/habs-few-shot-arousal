"""Test same-emotion calibration from six ratings using a cross-day donor prior."""

import numpy as np
from pooled_reve_meta_arousal import SHOTS
MIN_PEERS = 5
MIN_REPETITIONS = 2
MIN_NOISE = .25


def estimate_variances(training):
    clip = training.groupby(["day", "clip"])["arousal"]
    own = training.groupby(["participant", "day", "clip"])["arousal"]
    other_count = clip.transform("size") - own.transform("size")
    other_total = clip.transform("sum") - own.transform("sum")
    enough = other_count.ge(MIN_PEERS)
    rows = training.loc[enough].assign(residual=training.loc[enough, "arousal"] - other_total[enough] / other_count[enough])
    per_session = ["participant", "day"]
    rows["residual"] -= rows.groupby(per_session)["residual"].transform("mean")
    summary = rows.groupby([*per_session, "category"])["residual"].agg(["mean", "size"])
    overlap = summary.loc[summary["size"].ge(MIN_REPETITIONS), "mean"].unstack("day").dropna()
    if overlap.empty:
        raise ValueError("Both days need overlapping category ratings from training participants.")
    pair = overlap - overlap.groupby("category").transform("mean")
    products = pair[1] * pair[2]
    cross_day_covariance = products.groupby("participant").mean().mean()
    stable_variance = max(0., float(cross_day_covariance))
    total_variance = rows.assign(squared=rows["residual"].pow(2)).groupby(per_session)["squared"].mean().mean()
    return {"stable_variance": stable_variance, "noise_variance": max(MIN_NOISE, float(total_variance) - stable_variance),
            "paired_participants": overlap.index.get_level_values("participant").nunique(), "paired_categories": len(overlap)}


def category_changes(support_tags, query_tags, residuals, prior):
    if len(residuals) != SHOTS or len(support_tags) != SHOTS:
        raise ValueError("Category calibration needs exactly the original six earlier ratings.")
    matches = (query_tags[:, None] == support_tags) & (query_tags[:, None] != "<missing>")
    centered = residuals - residuals.mean()
    variance, noise = prior["stable_variance"], prior["noise_variance"]
    weights = variance / (variance * matches.sum(axis=1) + noise)
    return weights * (matches @ centered), weights * (matches @ np.roll(centered, 1)), matches.any(axis=1)
