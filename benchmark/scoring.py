"""Score the fixed later queries and summarize participant-level uncertainty."""

import numpy as np
import pandas as pd

from .protocol import BEST, BUDGETS, MONTAGES, SEED

RIDGE = "compact_ridge"
METADATA = "clip_metadata"
LOW_SENSORS = ("clip_metadata_plus_ecg", "clip_metadata_plus_eeg")


def cold_ridge(train, held):
    """Fit the fixed ridge control on 25 summaries using only legal donors."""
    x = np.stack(train.features)
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    x = (x - center) / scale
    y = train.arousal.to_numpy()
    weights = np.linalg.solve(x.T @ x + 100 * np.eye(x.shape[1]), x.T @ (y - y.mean()))
    return pd.Series(np.clip(y.mean() + ((np.stack(held.features) - center) / scale) @ weights, 1, 9),
                     index=held.index)


def ridge_forecasts(cold, support, query):
    residual = support.arousal.to_numpy() - cold.loc[support.index].to_numpy()
    point = cold.loc[query.index].to_numpy()
    return np.stack([np.clip(point + (0.5 * residual[:n].mean() if n else 0), 1, 9) for n in BUDGETS])


def score(query, prediction):
    target = query.arousal.to_numpy()
    mae = np.abs(prediction - target).mean()
    i, j = np.triu_indices(len(target), 1)
    clips = query["clip"].to_numpy()
    valid = (target[i] != target[j]) & (clips[i] != clips[j])
    i, j = i[valid], j[valid]
    order = np.sign(target[i] - target[j]) * np.sign(prediction[i] - prediction[j])
    return mae, (1 + order).mean() / 2 if len(order) else np.nan, len(order)


def score_participant(trials, estimate):
    mae, concordance, pairs = score(trials, estimate)
    return {"participant": trials["participant"].iloc[0], "trials": len(trials), "pairs": pairs,
            "mae": float(mae), "concordance": float(concordance)}


def summarize_scores(scores):
    models = {}
    for name, budgets in scores.items():
        curve = []
        for n, (mae, concordance, _) in enumerate(np.asarray(budgets).transpose(1, 2, 0)):
            eligible = concordance[np.isfinite(concordance)]
            curve.append({"ratings": n, "mae": float(mae.mean()),
                          "concordance": float(eligible.mean()) if len(eligible) else None})
        models[name] = curve
    return models


def bootstrap_samples(participants):
    return np.random.default_rng(SEED).integers(participants, size=(10000, participants))


def paired(gap, samples):
    return {"change": float(gap.mean()),
            "95pct": np.quantile(gap[samples].mean(axis=1), [.025, .975]).tolist()}


def paired_summary(losses, samples):
    contrasts = {}
    if BEST in losses:
        mae = losses[BEST]
        gaps = mae[1:] - mae[0]
        observed = gaps.mean(axis=1)
        boot = gaps[:, samples].mean(axis=2)
        width = np.quantile(np.abs(boot - observed[:, None]).max(axis=0), .95)
        later = mae[12] - mae[6]
        contrasts["rating_vs_zero"] = [
            {"ratings": n, "change": float(delta), "simultaneous_95pct": [float(delta - width), float(delta + width)]}
            for n, delta in enumerate(observed, 1)
        ]
        contrasts["12_minus_6"] = {**paired(later, samples), "improved": int((later < -1e-10).sum()),
                                    "tied": int((np.abs(later) <= 1e-10).sum()),
                                    "worse": int((later > 1e-10).sum())}
        contrasts["8_minus_6"] = paired(mae[8] - mae[6], samples)
        contrasts["12_minus_8"] = paired(mae[12] - mae[8], samples)
    sparse, wide = MONTAGES
    if wide in losses and sparse in losses:
        for n in (6, 8):
            contrasts[f"54_minus_18_at_{n}"] = paired(losses[wide][n] - losses[sparse][n], samples)
    if METADATA in losses:
        for name in LOW_SENSORS:
            if name in losses:
                contrasts[f"{name}_minus_metadata_at_6"] = paired(losses[name][6] - losses[METADATA][6], samples)
    return contrasts


def reliability(errors, samples):
    maes = np.stack([block.mean(axis=1) for block in errors])
    hits = np.stack([(block <= 1).mean(axis=1) for block in errors])
    meets = maes < 1
    eligible = np.asarray([block.shape[1] >= 4 for block in errors])
    splits = [np.stack([part.mean(axis=1) < 1 for part in np.array_split(block, 2, axis=1)])
              for block, use in zip(errors, eligible, strict=True) if use]
    both_halves = np.asarray(splits, dtype=bool).reshape((-1, 2, len(BUDGETS)))
    first, second = both_halves.transpose(1, 0, 2)

    curve = []
    for n in BUDGETS:
        curve.append({"ratings": n,
                      "mae_variance": float(maes[:, n].var(ddof=1)) if len(maes) > 1 else None,
                      "person_mae_p25_p50_p75": np.quantile(maes[:, n], [.25, .5, .75]).tolist(),
                      "participants_below_one": int(meets[:, n].sum()),
                      "participants_below_one_with_four_or_more_queries": int(meets[eligible, n].sum()),
                      "participant_weighted_fraction_within_one": float(hits[:, n].mean()),
                      "first_and_second_half_below_one": int((first[:, n] & second[:, n]).sum()),
                      "first_only_below_one": int((first[:, n] & ~second[:, n]).sum()),
                      "second_only_below_one": int((~first[:, n] & second[:, n]).sum())})
    changes = {}
    for higher, lower in ((2, 0), (6, 0), (12, 6)):
        changes[f"{higher}_minus_{lower}"] = {
            "newly_below_one": int((meets[:, higher] & ~meets[:, lower]).sum()),
            "no_longer_below_one": int((~meets[:, higher] & meets[:, lower]).sum()),
            "fraction_of_participants_below_one": paired(meets[:, higher].astype(float) - meets[:, lower], samples),
            "fraction_of_predictions_within_one": paired(hits[:, higher] - hits[:, lower], samples),
        }
    return {"participants_with_four_or_more_queries": int(eligible.sum()),
            "queries_in_split_audit": sum(block.shape[1] for block in errors if block.shape[1] >= 4),
            "curve": curve, "matched_changes": changes}
