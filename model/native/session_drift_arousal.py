"""Test whether a personal arousal trend estimated from six earlier ratings transfers to later clips."""

import numpy as np
from benchmark.protocol import BUDGETS
from pooled_reve_meta_arousal import SHOTS
from raw_sensor_residual_arousal import training_residuals
SECONDS_PER_MINUTE = 60.
MAX_DISTANCE_MINUTES = 5.
SLOPE_PENALTY = .25
MAX_SHIFT = 1.
MIN_CLIP_DONORS = 6
GLOBAL_SLOPES = (0., -.05, .05, -.1, .1, -.15, .15)
PERSONAL_GAINS = (0., .05, -.05, .15, -.15, .3, -.3)


def trend_terms(support_time, support_residual, query_time):
    """Measure the bounded time contrast and two estimates of the support slope."""
    if (len(support_time) != SHOTS or len(support_residual) != SHOTS or not np.isfinite(support_residual).all()
            or not np.isfinite(support_time).all() or not np.isfinite(query_time).all()
            or (np.diff(support_time) <= 0).any() or (query_time <= support_time[-1]).any()):
        raise ValueError("Six finite, chronological ratings must come before every scored clip.")
    centered = (support_time - support_time.mean()) / SECONDS_PER_MINUTE
    distance = np.clip((query_time - support_time.mean()) / SECONDS_PER_MINUTE, 0., MAX_DISTANCE_MINUTES)
    # Regularize slopes when the support times are close together.
    divisor = centered @ centered + SLOPE_PENALTY
    slope = (centered @ support_residual) / divisor
    reversed_slope = (centered @ support_residual[::-1]) / divisor
    return distance, slope, reversed_slope


def shift(distance, slope, population, gain):
    return np.clip(distance * (population + gain * slope), -MAX_SHIFT, MAX_SHIFT)


def fit_drift(donors):
    """Select two small gains on chronological episodes from fitting-only donors."""
    distinct = donors.groupby("clip")["participant"].transform("nunique")
    eligible = donors.loc[distinct >= MIN_CLIP_DONORS]
    residual = eligible.assign(residual=training_residuals(eligible, donors))
    episodes = []
    for _, rows in residual.groupby("participant", sort=False):
        ordered = rows.sort_values("onset", kind="stable").drop_duplicates("clip")
        support, query = ordered.iloc[:SHOTS], ordered.iloc[BUDGETS[-1]:]
        if query.empty:
            continue
        earlier = support["residual"].to_numpy()
        distance, slope, _ = trend_terms(support["onset"].to_numpy(), earlier, query["onset"].to_numpy())
        # A member's mean early residual is the level control during development.
        target = query["residual"].to_numpy() - earlier.mean()
        episodes.append((target, distance, slope))
    if not episodes:
        raise ValueError("The fitting donors must provide later distinct clips after twelve earlier trials.")

    def error(population, gain):
        return float(np.mean([np.abs(target - shift(t, slope, population, gain)).mean()
                              for target, t, slope in episodes]))

    global_losses = [error(population, 0.) for population in GLOBAL_SLOPES]
    population = GLOBAL_SLOPES[int(np.argmin(global_losses))]
    personal_losses = [error(population, gain) for gain in PERSONAL_GAINS]
    return {"population_slope": population, "personal_gain": PERSONAL_GAINS[int(np.argmin(personal_losses))],
            "development_global_mae": global_losses, "development_personal_mae": personal_losses,
            "development_people": len(episodes), "development_queries": sum(len(x[0]) for x in episodes)}
