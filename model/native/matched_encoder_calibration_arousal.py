"""Train the same calibration corrections on donor forecasts with portable EEG selection."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from arousal_baseline import load_labels
from benchmark.protocol import later_queries
from category_calibration_arousal import estimate_variances
from compare_stimulus_encoders import paired_results
from expanded_frozen_donor_arousal import load_expansion
from benchmark.recordings import checked_json, checksum as file_hash, ratings_digest
from extract_donor_reve import LABELS
from finetune_arousal import emit, save_or_verify
from frozen_sensor_arousal import trial_digest
from matched_donor_offset import MAX_SHIFT, MEAN, PENALTY, PROFILE, fit_offsets, offset, support_profile
from matched_offset_donor_replay import PROXY_PENALTY_INDEX
from median_fusion_arousal import ordinal_median
from nested_median_penalty import INNER_FOLDS, INNER_SEED_OFFSET, PENALTIES, evaluate_inner, inner_representation
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from pooled_reve_meta_arousal import SHOTS, participant_groups
from rating_format_precision import fit_precision
from rating_format_readout import fit_formats
from raw_sensor_residual_arousal import CORRECTION, training_residuals
from replay_best_arousal import ENDPOINT, WAVEFORM, load_waveforms, predict_episode, predict_waveform, time_update
from restricted_supervised_encoder import SELECTED, evaluate_restricted, restricted_features
from reve_increment_arousal import check_joint_holdout
from benchmark.protocol import BUDGETS
from semantic_residual_arousal import REFERENCE
from semantic_residual_calibration import calibration_parts, probability_mass, semantic_distributions, theme_vectors
from session_drift_arousal import fit_drift
from tag_sensor_arousal import load_catalog
from waveform_ordinal_update_arousal import odds_median
BASE = 'verified_baseline'
NEW_MEAN = 'selected_encoder_mean_offset'
NEW_PROFILE = 'selected_encoder_profile_offset'
ARMS = (BASE, MEAN, PROFILE, NEW_MEAN, NEW_PROFILE)
PAIRS = (*((BASE, arm) for arm in ARMS[1:]), (MEAN, NEW_MEAN), (PROFILE, NEW_PROFILE))
FILES = {'best': 'best-arousal.json', 'cold': 'monotone-calibration-arousal.json', 'matched': 'matched-offset-arousal.json'}
VARIANCE = 'variance'
SUPERVISED = 'restricted_supervision'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, action='append', required=True)
    for key in ('reve', 'timestral', 'provenance', 'roster', 'donors', 'extra-reve', 'extra-timestral',
                'clip-model', 'semantic', 'onset', 'end', 'best', 'cold-support', 'matched', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--panel', choices=PANELS)
    parser.add_argument('--fold', type=int, choices=range(1, OUTER_FOLDS + 1))
    parser.add_argument('--resume', action='store_true')
    parser.set_defaults(smoke_donors=None)
    args = parser.parse_args()
    if tuple(path.name for path in args.data) != PANELS:
        parser.error('Pass all four original HABS panels in archived order.')
    if (args.panel is None) != (args.fold is None):
        parser.error('Choose an original panel and fold together for a smoke run.')
    return args


def choose_encoder(features, fit, allowed, categories, seed):
    selection_seed = seed + INNER_SEED_OFFSET
    assignments = np.random.default_rng(selection_seed).permutation(sorted(fit['participant'].unique()))
    score_blocks, blocks = [], []
    for split, names in enumerate(np.array_split(assignments, INNER_FOLDS), 1):
        child_seed = selection_seed + split
        primary, variance = evaluate_inner(features, fit, allowed, categories, names, child_seed)
        losses, supervised = evaluate_restricted(features, fit, allowed, categories, names, child_seed, variance)
        if not np.array_equal(primary, losses[:, 0]) or variance['queries'] != supervised['queries']:
            raise ValueError('Both families must use the same calibration and the same validation trials.')
        score_blocks.append(losses)
        record = {key: variance[key] for key in ('seed', 'fit_sha256', 'held_sha256', 'mask_sha256', 'peer_sha256', 'people', 'queries')}
        blocks.append({**record, 'loss_sum': losses.sum(axis=0).tolist()})
    mean_loss = np.concatenate(score_blocks).mean(axis=0)
    family = int(mean_loss[1].min() < mean_loss[0].min())
    penalty_index = int(np.argmin(mean_loss[family]))
    return {'family': (VARIANCE, SUPERVISED)[family], 'penalty_index': penalty_index, 'penalty': PENALTIES[penalty_index],
            'mean_mae': mean_loss.tolist(), 'subfolds': blocks}


def summed_changes(legacy, new):
    cold = np.concatenate([abs(np.asarray(a['cold_support']) - b['cold_support']) for a, b in zip(legacy, new, strict=True)])
    query = np.concatenate([abs(np.asarray(a['forecasts'][SHOTS]) - b['forecasts'][SHOTS]) for a, b in zip(legacy, new, strict=True)])
    return {'cold_trials': len(cold), 'cold_difference_sum': float(cold.sum()), 'query_trials': len(query),
            'query_difference_sum': float(query.sum())}


def inner_replay(args, path, source, fit, held, additional, allowed, features, signals, catalog, themes, seed,
                 prior, supervised, archive, receipt):
    day_one = allowed.loc[allowed['day'].eq(1)].drop(columns='category')
    scope = {'seed': seed, 'fit_sha256': trial_digest(fit), 'held_sha256': trial_digest(held),
             'mask_sha256': sha256(held['held_clip'].to_numpy()).hexdigest(), 'peer_sha256': ratings_digest(day_one)}
    if (any(archive['identity'][key] != value or prior[key] != value or supervised[key] != value for key, value in scope.items())
            or archive['identity']['extra_sha256'] != trial_digest(additional)
            or archive['identity']['allow_sha256'] != ratings_digest(allowed)
            or archive['identity']['fixed_projection_index'] != PROXY_PENALTY_INDEX
            or file_hash(source / 'waveform.pt') != archive['waveform_sha256']):
        raise ValueError('The old forecast must use the same donor scope and verified waveform.')
    for table in (fit, additional, allowed):
        check_joint_holdout(table, held.loc[held['held_clip']])
    identity = {**scope, 'old_donor_sha256': receipt['checkpoint_sha256'], 'waveform_sha256': archive['waveform_sha256'],
                'encoder_head_receipt': sha256(json.dumps([prior, supervised], sort_keys=True).encode()).hexdigest(), 'version': 1}
    groups = [(member, *later_queries(member)) for _, member in held.groupby('participant', sort=False)]
    groups = [(member, support, query) for member, support, query in groups if not query.empty]
    scopes = [(s.index.tolist(), q.index.tolist()) for _, s, q in groups]
    legacy = archive['episodes']
    if scopes != [(row['support'], row['query']) for row in legacy] or len(scopes) != receipt['people'] or sum(
            len(q) for _, q in scopes) != receipt['queries']:
        raise ValueError('Donor calibration must use the same early and later rosters.')
    if path.exists():
        saved = json.loads(path.read_text())
        episodes = saved['episodes']
        if (not args.resume or saved['identity'] != identity
                or scopes != [(row['support'], row['query']) for row in episodes]):
            raise ValueError(f'{path} must match the verified donor sources and chronological rosters.')
        for row in episodes:
            cold_scores, query_scores = np.asarray(row['cold_support']), np.asarray(row['forecasts'])
            if (cold_scores.shape != (len(row['support']),) or query_scores.shape != (len(BUDGETS), len(row['query']))
                    or not ((1. <= cold_scores) & (cold_scores <= 9.)).all()
                    or not ((1. <= query_scores) & (query_scores <= 9.)).all()):
                raise ValueError(f'{path} must contain one bounded forecast for every original trial and prefix.')
        if saved['movement'] != summed_changes(legacy, episodes):
            raise ValueError(f'{path} must reproduce the archived movement from the original donor forecasts.')
        return saved
    categories = catalog['default_emotion_label']
    selection = choose_encoder(features, fit, day_one, categories, seed)
    _, variance_test = inner_representation(features, fit, held, seed)
    old = variance_test @ prior['heads'][PROXY_PENALTY_INDEX]
    if selection['family'] == SUPERVISED:
        (_, test), _ = restricted_features(features, fit, held, training_residuals(fit, day_one), seed)
        new = test @ supervised['heads'][selection['penalty_index']]
    else:
        new = variance_test @ prior['heads'][selection['penalty_index']]
    wave = predict_waveform(source / 'waveform.pt', signals, fit, held, day_one, archive['identity'], seed, True)
    plain, cdf, tags = semantic_distributions(pd.concat((fit, additional)), held, catalog, themes)
    cold = ordinal_median(cdf)
    mass = probability_mass(cdf)
    drift, precision = fit_drift(additional), fit_precision(day_one, seed)['pooled']
    fmt, variance = fit_formats(day_one, categories, seed), estimate_variances(allowed)
    raw_odds = odds_median(cdf, cold, CORRECTION * wave)
    arms = (REFERENCE, WAVEFORM, ENDPOINT, 'archive', 'selected')
    fresh = []
    for (member, support, query), archived in zip(groups, legacy, strict=True):
        s, q = (held.index.get_indexer(part.index) for part in (support, query))
        observed, time = support['arousal'].to_numpy(), support['onset'].to_numpy()
        base = [calibration_parts(mass, tags, cold, s[:n], q, observed[:n], variance)[0] for n in BUDGETS]
        scores = {name: [[] for _ in BUDGETS] for name in arms}
        storage = {name: [[] for _ in BUDGETS] for name in arms}
        start = member['onset'].min()
        predict_episode(held, support, query, start, (wave, cdf, cold, ordinal_median(plain), tags),
                        (drift, precision, fmt, variance, {'archive': old, 'selected': new}), base, slice(None), storage, scores)
        empty = np.empty(0)
        clock = time_update(empty, empty, time, start, empty, drift)
        neutral = (raw_odds[s] + clock).clip(1., 9.)
        previous = (neutral + CORRECTION * old[s]).clip(1., 9.)
        if previous.tolist() != archived['cold_support'] or storage['archive'] != archived['forecasts']:
            raise ValueError('The unchanged EEG path must replay archived early and later scores exactly.')
        fresh.append({'support': archived['support'], 'query': archived['query'],
                      'cold_support': (neutral + CORRECTION * new[s]).clip(1., 9.).tolist(), 'forecasts': storage['selected']})
    saved = {'identity': identity, 'selection': selection, 'episodes': fresh, 'movement': summed_changes(legacy, fresh)}
    save_or_verify(path, saved, args.resume)
    return saved


def replay_fold(args, original, extra, ratings, features, signals, catalog, themes, panel, group, fold, proof,
                hashes, config, scores):
    name = panel['panel'].iloc[0]
    relative = Path(name) / f'fold_{fold}'
    seed = OUTER_SEED + fold
    roots = {'best': args.best, 'cold': args.cold_support, 'matched': args.matched}
    best, cold, matched = (checked_json(roots[key] / relative / FILES[key], hashes[key]) for key in FILES)
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    excluded = panel.loc[clips, 'clip']
    fit, expansion, labeled = (rows.loc[~rows['participant'].isin(group) & ~rows['clip'].isin(excluded)]
                              for rows in (original, extra, ratings))
    keys = {'panel': name, 'fold': fold, 'held_sha256': trial_digest(held),
            'holdout_mask_sha256': sha256(held['held_clip'].to_numpy()).hexdigest()}
    baseline = best['forecasts'][SELECTED]
    if (any(proof[key] != value or any(model['identity'][key] != value for model in (best, cold, matched))
            for key, value in keys.items()) or matched['identity']['waveform_fit_sha256'] != trial_digest(fit)
            or matched['identity']['drift_fit_sha256'] != trial_digest(expansion)
            or matched['identity']['category_ratings_sha256'] != ratings_digest(labeled)
            or matched['identity']['best_checkpoint_sha256'] != hashes['best']
            or matched['identity']['cold_checkpoint_sha256'] != hashes['cold']
            or baseline != cold['forecasts'][BASE] or baseline != matched['forecasts'][BASE]):
        raise ValueError('The archived forecasts and current data must use the original held rosters.')
    start = seed + INNER_SEED_OFFSET
    groups = np.array_split(np.random.default_rng(start).permutation(sorted(fit['participant'].unique())), INNER_FOLDS)
    archive_scope = zip(groups, best['variance_selection']['inner_folds'], best['projection']['inner_folds'],
                        matched['inner_folds'], strict=True)
    ref, updated, receipts = [], [], []
    for i, (donors, prior, restricted, receipt) in enumerate(archive_scope, 1):
        source = args.matched / relative / f'inner_{i}'
        archive = checked_json(source / 'donor-predictions.json', receipt['checkpoint_sha256'])
        child_seed = start + i
        member, query = joint_masks(fit, donors, np.random.default_rng(child_seed))
        training, testing = fit.loc[~member & ~query], fit.loc[member].assign(held_clip=query[member])
        forbidden = fit.loc[query, 'clip']
        expanded, available = (rows.loc[~rows['participant'].isin(donors) & ~rows['clip'].isin(forbidden)]
                               for rows in (expansion, labeled))
        path = args.out / relative / f'inner_{i}' / 'donor-forecasts.json'
        changed = inner_replay(args, path, source, training, testing, expanded, available, features, signals,
                               catalog, themes, child_seed, prior, restricted, archive, receipt)
        ref.extend(archive['episodes'])
        updated.extend(changed['episodes'])
        receipts.append({'sha256': file_hash(path), 'family': changed['selection']['family'], 'penalty': changed['selection']['penalty'],
                         **changed['movement']})
        emit('matched_encoder_donor_block', panel=name, fold=fold, inner=i, **receipts[-1])
    old_track = fit_offsets(original, ref, BUDGETS)
    fresh_track = fit_offsets(original, updated, BUDGETS)
    if old_track != matched['offset_coefficients']:
        raise ValueError('The archived offset coefficients must reproduce exactly.')
    early = {row['participant']: row['scores'] for row in cold['cold_support']}
    forecasts = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    position = people = rank_pairs = 0
    for person, member in held.groupby('participant', sort=False):
        support, query = later_queries(member)
        if query.empty:
            continue
        take = slice(position, position + len(query))
        cold_scores = np.asarray(early[person])
        y, time = support['arousal'].to_numpy(), support['onset'].to_numpy()
        for n in BUDGETS:
            base = np.asarray(baseline[n][take])
            x = support_profile(cold_scores[:n], y[:n], time[:n]) if n else []
            shifts = {MEAN: offset(old_track[n][MEAN], x), PROFILE: offset(old_track[n][PROFILE], x),
                      NEW_MEAN: offset(fresh_track[n][MEAN], x), NEW_PROFILE: offset(fresh_track[n][PROFILE], x)}
            track = {BASE: base, **{arm: (base + value).clip(1., 9.) for arm, value in shifts.items()}}
            for arm, values in track.items():
                forecasts[arm][n].extend(values.tolist())
                scores[arm][n].append(score_participant(query, values))
        position = take.stop
        people += 1
        rank_pairs += scores[BASE][0][-1]['pairs']
    if (position, people, rank_pairs) != (proof['queries'], proof['people'], proof['ranking_pairs']) or any(
            forecasts[arm] != matched['forecasts'][arm] for arm in (BASE, MEAN, PROFILE)):
        raise ValueError('Every budget must preserve the matched held benchmark and both legacy offsets.')
    path = args.out / relative / 'matched-encoder-calibration-arousal.json'
    identity = {**config, **keys, 'source_checkpoints': hashes, 'fit_sha256': trial_digest(fit)}
    save_or_verify(path, {'identity': identity, 'inner': receipts, 'old_offsets': old_track, 'updated_offsets': fresh_track,
                          'forecasts': forecasts}, args.resume)
    summary = {'panel': name, 'fold': fold, 'queries': position, 'donor_people': len(updated),
               'donor_queries': sum(len(row['query']) for row in updated), 'checkpoint_sha256': file_hash(path)}
    emit('matched_encoder_calibration_fold', **summary)
    return summary


def main():
    args = parse_args()
    torch.set_num_threads(1)
    original, features, proof, sources = load_sources(args)
    extra, _, _, expansion = load_expansion(args, sources, original)
    extra.index += len(original)
    labels = args.data[0] / LABELS
    signals, waveform = load_waveforms(args, original, sources, file_hash(labels))
    catalog = load_catalog(labels)
    ratings = load_labels(labels).rename(columns={'participant_id': 'participant', 'video': 'clip', 'rating_arousal': 'arousal'})
    ratings = ratings.loc[ratings['day'].isin((1, 2))].assign(category=lambda rows: catalog['default_emotion_label'].reindex(rows['clip']).to_numpy())
    themes, theme_hash = theme_vectors(args.clip_model, args.semantic / 'theme-embeddings.npz', catalog, file_hash(labels))
    roots = {'best': args.best, 'cold': args.cold_support, 'matched': args.matched}
    paths = {name: root / 'results.json' for name, root in roots.items()}
    hashes = {name: file_hash(path) for name, path in paths.items()}
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    shared = {**waveform, 'sources': sources, 'expansion': expansion, 'themes_sha256': theme_hash,
              'semantic_report_sha256': file_hash(args.semantic / 'results.json'), 'budgets': list(BUDGETS),
              'fixed_benchmark_ratings': SHOTS}
    if (any(report['configuration'][key] != value for report in reports.values() for key, value in shared.items())
            or reports['matched']['configuration']['best_report_sha256'] != hashes['best']
            or reports['matched']['configuration']['cold_report_sha256'] != hashes['cold']):
        raise ValueError('Use the exact original waveforms, labels, and portable forecast sources.')
    index = {name: {(row['panel'], row['fold']): row['checkpoint_sha256'] for row in report['fold_audit']}
             for name, report in reports.items()}
    if any(folds.keys() != proof.keys() for folds in index.values()):
        raise ValueError('Each report must cover the original joint holdouts.')
    config = {**shared, 'source_reports': hashes, 'penalties': list(PENALTIES), 'old_penalty_index': PROXY_PENALTY_INDEX,
              'selection_folds': INNER_FOLDS, 'offset_penalty': PENALTY, 'max_shift': MAX_SHIFT, 'version': 1}
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds = []
    for name, panel in original.groupby('panel', sort=False):
        for fold, held in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                checks = {label: item[key] for label, item in index.items()}
                folds.append(replay_fold(args, original, extra, ratings, features, signals, catalog, themes, panel, held,
                                         fold, proof[key], checks, config, scores))
    tables = {arm: [pd.DataFrame(people) for people in results] for arm, results in scores.items()}
    metrics = {str(n): {f'{arm}_vs_{ref}': paired_results(tables[ref][n], tables[arm][n]) for ref, arm in PAIRS}
               for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f'{NEW_MEAN}_vs_{BASE}']
        if (len(folds), six['people'], six['trials'], six['non_tied_distinct_clip_pairs']) != (20, 77, 341, 793) or sum(
                row['donor_queries'] for row in folds) != 5987 or sum(row['donor_people'] for row in folds) != 1388:
            raise ValueError('Keep all fixed benchmark and matched donor trials.')
    filename = 'results.json' if args.panel is None else f'smoke-{args.panel}-{args.fold}.json'
    save_or_verify(args.out / filename, {'configuration': config, 'fold_audit': folds, 'budget_metrics': metrics}, args.resume)


if __name__ == "__main__":
    main()
