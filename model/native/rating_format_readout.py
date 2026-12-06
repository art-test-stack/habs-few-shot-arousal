"""Infer recorded rating format from the chronological calibration prefix."""

import numpy as np
import pandas as pd
from scipy.special import softmax

GRID = np.linspace(1., 9., 33)
FORMATS = ("whole_numbers", "fractional")
EVIDENCE = ("endpoint", "interior_integer", "fractional")
MINIMUM_DONOR_RATINGS = 8
EVIDENCE_SMOOTHING = .25
TAG_PRIOR_DONORS = 8.


def evidence(ratings):
    integer = np.isclose(ratings, np.rint(ratings), rtol=0., atol=1e-8)
    endpoint = (ratings == 1.) | (ratings == 9.)
    return np.where(endpoint, 0, np.where(integer, 1, 2))


def observed_format(rows):
    return rows.assign(fractional=evidence(rows["arousal"].to_numpy()) == 2).groupby("participant", sort=False)["fractional"].any()


def median(cdf):
    return float(np.interp(.5, cdf, GRID))


def bank(rows):
    shifts, counts = {}, {}
    for emotion, trials in rows.groupby("emotion", sort=True):
        weight = 1. / trials.groupby("participant")["arousal"].transform("size").to_numpy()
        observed = trials["arousal"].to_numpy()[:, None] <= GRID
        prior = np.average(observed, axis=0, weights=weight)
        pooled = median(prior)
        shifts[emotion], counts[emotion] = [], []
        for mode in range(len(FORMATS)):
            keep = trials["mode"].eq(mode).to_numpy()
            relevant = weight[keep]
            likelihood = observed[keep].T @ relevant
            cdf = (TAG_PRIOR_DONORS * prior + likelihood) / (TAG_PRIOR_DONORS + relevant.sum())
            shifts[emotion].append(median(cdf) - pooled)
            counts[emotion].append(int(trials.loc[keep, "participant"].nunique()))
    return shifts, counts


def fit_formats(ratings, catalog, seed):
    count = ratings.groupby("participant")["arousal"].transform("size")
    retained = ratings.loc[count.ge(MINIMUM_DONOR_RATINGS)].copy()
    format_by_person = observed_format(retained)
    mode = format_by_person.astype(int)
    counts = np.bincount(mode.to_numpy(), minlength=len(FORMATS))
    if (counts == 0).any():
        raise ValueError("Every fold needs training donors with both rating formats.")
    prior = counts / counts.sum()
    per_person = []
    for _, donor in retained.groupby("participant", sort=False):
        kinds = evidence(donor["arousal"].to_numpy())
        per_person.append(np.bincount(kinds, minlength=len(EVIDENCE)) / len(kinds))
    per_person = np.asarray(per_person)
    likelihood = np.stack([per_person[mode.to_numpy() == label].sum(axis=0) + EVIDENCE_SMOOTHING
                           for label in range(len(FORMATS))])
    likelihood /= likelihood.sum(axis=1, keepdims=True)
    retained["mode"] = retained["participant"].map(mode)
    retained["emotion"] = catalog.reindex(retained["clip"]).fillna("<missing>").to_numpy()
    aligned, tag_counts = bank(retained)
    labels = np.random.default_rng(seed).permutation(mode.to_numpy())
    shuffled, _ = bank(retained.assign(mode=retained["participant"].map(pd.Series(labels, index=mode.index))))
    return {"prior": prior.tolist(), "likelihood": likelihood.tolist(), "donors": counts.tolist(),
            "rating_count": len(retained), "tag_counts": tag_counts, "aligned": aligned, "shuffled": shuffled}


def posterior(ratings, state):
    likelihood = np.asarray(state["likelihood"])
    return softmax(np.log(state["prior"]) + np.log(likelihood[:, evidence(ratings)]).sum(axis=1))
