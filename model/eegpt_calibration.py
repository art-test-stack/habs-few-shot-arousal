"""Verify donor forecasts and fit support-centered EEGPT calibration models."""

import numpy as np

from benchmark.recordings import checked_json
from matched_arousal_bands_arousal import inner_episodes
from pooled_reve_meta_arousal import SHOTS

WAVEFORM_SHA = 'f52f71c6476abdd1c7ee21b74165c05ec4078be1f407a81c9513ee24154864cb'
RIDGE, MAX_SHIFT = .10, .75
BASE = 'verified_baseline'
FILES = {'best': 'best-arousal.json', 'cold': 'monotone-calibration-arousal.json',
         'matched': 'matched-offset-arousal.json', 'encoder': 'matched-encoder-calibration-arousal.json'}


def load_verified_donor_episodes(args, relative, fit, seed, best, original, encoder):
    previous = inner_episodes(args.matched / relative, fit, seed, original, best)
    further = []
    checksums = []
    for i, (older, replayed) in enumerate(zip(original['inner_folds'], encoder['inner'], strict=True), 1):
        digest = replayed['sha256']
        entry = checked_json(args.encoder / relative / f'inner_{i}' / 'donor-forecasts.json', digest)
        if entry['identity']['old_donor_sha256'] != older['checkpoint_sha256'] or entry['identity']['seed'] != older['seed']:
            raise ValueError('The selected encoder replay must reference the original donor forecasts.')
        further.extend(entry['episodes'])
        checksums.append(digest)
    if [(row['support'], row['query']) for row in previous] != [(row['support'], row['query']) for row in further]:
        raise ValueError('Both donor replays must cover the exact same chronological episodes.')
    return further, checksums


def normalize_by_participant_energy(features, fit):
    groups = tuple(fit.groupby('participant', sort=False).indices.values())
    normalized, energies = {}, {}
    for arm, values in features.items():
        subset = values[fit.index].astype(float)
        energy = float(np.mean([np.square(subset[ids] - subset[ids].mean(axis=0)).sum(axis=1).mean() for ids in groups]))
        if not np.isfinite(energy) or energy <= 0.:
            raise ValueError(f'{arm} must vary in the legal fit roster.')
        normalized[arm] = values / np.sqrt(energy)
        energies[arm] = energy
    return normalized, energies


def support_centered_features(values, support, query):
    if not len(support):
        return np.zeros((len(query), values.shape[1]))
    return values[query] - values[support].mean(axis=0)


def fit_donor_ridge(original, episodes, normalized):
    target = np.concatenate([original.loc[episode['query'], 'arousal'].to_numpy() - episode['forecasts'][SHOTS]
                             for episode in episodes])
    weights = np.concatenate([np.full(len(row['query']), 1. / (len(row['query']) * len(episodes))) for row in episodes])
    models = {}
    for name, values in normalized.items():
        design = np.concatenate([support_centered_features(values, row['support'][:SHOTS], row['query']) for row in episodes])
        weighted = design.T * weights
        beta = np.linalg.solve(weighted @ design + RIDGE * np.eye(design.shape[1]), weighted @ target)
        models[name] = {'coefficients': beta.tolist(), 'donor_residual_mse': float(weights @ (target - design @ beta)**2)}
    return models
