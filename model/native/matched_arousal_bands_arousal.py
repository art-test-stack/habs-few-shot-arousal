"""Replay three-band calibration on the fixed HABS participant-and-clip holdout."""

from hashlib import sha256
import numpy as np
from benchmark.protocol import joint_masks
from benchmark.protocol import later_queries
from frozen_sensor_arousal import trial_digest
from nested_median_penalty import INNER_FOLDS, INNER_SEED_OFFSET
from benchmark.recordings import checked_json, checksum as file_hash


def inner_episodes(root, fit, seed, matched, best):
    seed += INNER_SEED_OFFSET
    participants = sorted(fit["participant"].unique())
    groups = np.array_split(np.random.default_rng(seed).permutation(participants), INNER_FOLDS)
    output = []
    records = zip(groups, matched["inner_folds"], best["variance_selection"]["inner_folds"], strict=True)
    for i, (group, receipt, prior) in enumerate(records, 1):
        path = root / f"inner_{i}"
        inner = checked_json(path / "donor-predictions.json", receipt["checkpoint_sha256"])
        who, clips = joint_masks(fit, group, np.random.default_rng(seed + i))
        held = fit.loc[who].assign(held_clip=clips[who])
        keys = {"seed": seed + i, "fit_sha256": trial_digest(fit.loc[~who & ~clips]),
                "held_sha256": trial_digest(held),
                "mask_sha256": sha256(held["held_clip"].to_numpy()).hexdigest()}
        if (any(inner["identity"][key] != value or prior[key] != value for key, value in keys.items())
                or inner["identity"]["best_checkpoint_sha256"] != matched["identity"]["best_checkpoint_sha256"]
                or file_hash(path / "waveform.pt") != inner["waveform_sha256"]):
            raise ValueError("Both donor exclusion masks and the original model must match.")
        expected = []
        for _, member in held.groupby("participant", sort=False):
            early, late = later_queries(member)
            if not late.empty:
                expected.append((early.index.tolist(), late.index.tolist()))
        found = [(row["support"], row["query"]) for row in inner["episodes"]]
        if found != expected or len(found) != receipt["people"] or sum(len(q) for _, q in found) != receipt["queries"]:
            raise ValueError("The classifier must use the exact matched held-donor episodes.")
        output.extend(inner["episodes"])
    return output
