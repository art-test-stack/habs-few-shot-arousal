"""Estimate rating offset precision from clips shared by both donor formats."""

import numpy as np
import pandas as pd
from rating_format_readout import MINIMUM_DONOR_RATINGS, observed_format
MINIMUM_DONORS_PER_CLIP = 3
MINIMUM_CLIPS_PER_PERSON = 4
VARIANCE_FLOOR = .05


def matched_residuals(ratings):
    counts = ratings.groupby("participant")["arousal"].transform("size")
    eligible = ratings.loc[counts.ge(MINIMUM_DONOR_RATINGS)]
    mode = observed_format(eligible).astype(int)
    rows = eligible.groupby(["participant", "clip"], as_index=False, sort=False)["arousal"].mean()
    rows["mode"] = rows["participant"].map(mode)
    counts = rows.groupby(["clip", "mode"])["participant"].size().unstack(fill_value=0)
    shared = counts.index[counts.reindex(columns=[0, 1], fill_value=0).ge(MINIMUM_DONORS_PER_CLIP).all(axis=1)]
    rows = rows.loc[rows["clip"].isin(shared)].copy()
    by_clip = rows.groupby(["clip", "mode"])["arousal"].agg(["sum", "size"])
    own = rows["mode"].to_numpy()
    values = rows["arousal"].to_numpy()
    means = []
    for kind in (0, 1):
        summary = by_clip.xs(kind, level="mode").reindex(rows["clip"])
        remove = own == kind
        means.append((summary["sum"].to_numpy() - values * remove) / (summary["size"].to_numpy() - remove))
    rows["residual"] = values - .5 * (means[0] + means[1])
    return rows, shared


def moments(donors, groups):
    estimate = []
    for kind in (0, 1):
        part = donors.loc[groups.eq(kind)]
        if len(part) < 2:
            raise ValueError("Every fold needs multiple donors per recorded format on matched training clips.")
        within = float(part["var"].mean())
        between = float(part["mean"].var() - (part["var"] / part["size"]).mean())
        estimate.append({"donors": len(part), "within": max(within, VARIANCE_FLOOR), "between": max(between, VARIANCE_FLOOR)})
    return estimate


def fit_precision(ratings, seed):
    rows, shared = matched_residuals(ratings)
    donors = rows.groupby("participant", sort=False)["residual"].agg(["mean", "var", "size"])
    donors = donors.loc[donors["size"].ge(MINIMUM_CLIPS_PER_PERSON)]
    groups = rows.drop_duplicates("participant").set_index("participant")["mode"].loc[donors.index]
    aligned = moments(donors, groups)
    permuted = pd.Series(np.random.default_rng(seed).permutation(groups.to_numpy()), index=groups.index)
    shuffled = moments(donors, permuted)
    weights = [state["donors"] for state in aligned]
    pooled = {key: float(np.average([state[key] for state in aligned], weights=weights)) for key in ("within", "between")}
    return {"aligned": aligned, "shuffled": shuffled, "pooled": pooled, "matched_clips": len(shared),
            "matched_rows": len(rows), "donor_trials_in_moments": int(donors["size"].sum())}
