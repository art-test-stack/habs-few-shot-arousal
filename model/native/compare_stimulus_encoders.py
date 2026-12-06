"""Compare frozen stimulus features on matched six-rating HABS queries."""

import numpy as np
from benchmark.protocol import SEED as OUTER_SEED


def paired_results(reference, candidate):
    combined = reference.merge(candidate, on="participant", suffixes=("_reference", "_candidate"), validate="one_to_one")
    if len(combined) != len(reference) or len(combined) != len(candidate):
        raise ValueError("Both encoders must score the same participants.")
    for column in ("trials", "pairs"):
        if not combined[f"{column}_reference"].equals(combined[f"{column}_candidate"]):
            raise ValueError("Both encoders must score the same query coverage.")
    result = {"people": len(combined), "trials": int(combined["trials_reference"].sum()),
              "ranking_people": int(combined["pairs_reference"].gt(0).sum()),
              "non_tied_distinct_clip_pairs": int(combined["pairs_reference"].sum())}
    for metric in ("mae", "concordance"):
        paired = combined[[f"{metric}_reference", f"{metric}_candidate"]].dropna()
        if paired.empty:
            continue
        left, right = paired.to_numpy().T
        delta = right - left
        indices = np.random.default_rng(OUTER_SEED).integers(len(delta), size=(10000, len(delta)))
        result[metric] = {"reference": float(left.mean()), "candidate": float(right.mean()),
                          "candidate_minus_reference": float(delta.mean()),
                          "participant_bootstrap_95pct": np.quantile(delta[indices].mean(axis=1), [.025, .975]).tolist()}
    return result
