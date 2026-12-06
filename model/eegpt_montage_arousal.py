"""Compare matched 18- and 54-lead EEGPT representations on the fixed HABS benchmark."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
from pyedflib import EdfReader
from scipy.signal import resample, resample_poly
import torch
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from benchmark.protocol import later_queries
from compare_stimulus_encoders import paired_results
from eegpt_calibration import (
    BASE, FILES, MAX_SHIFT, RIDGE, fit_donor_ridge, load_verified_donor_episodes,
    normalize_by_participant_energy, support_centered_features,
)
from eegpt_arousal import (
    BATCH, FROZEN, PATCH, PATCH_INDICES, PATCH_VIEWS, REVISION, SKETCH, VOCABULARY, WAVEFORM_SHA,
    WEIGHTS_SHA, WIDTH, models_from_weights, prepare, projection,
)
from finetune_arousal import emit, save_or_verify, write_atomic
from frozen_sensor_arousal import trial_digest
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from pooled_reve_meta_arousal import SHOTS, participant_groups
from raw_sensor_residual_arousal import verified_panel
from restricted_supervised_encoder import SELECTED
from benchmark.protocol import BUDGETS
from benchmark.recordings import checked_json, checksum as file_hash

FULL_EEG = ("AF3", "AF4", "AF7", "AF8", "C1", "C2", "C3", "C4", "C5", "C6", "CP1", "CP2", "CP3", "CP4", "CP5",
            "CP6", "F1", "F10", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "FC1", "FC2", "FC3", "FC4", "FC5",
            "FC6", "FCz", "FT7", "FT8", "Fp1", "Fp2", "Fz", "O1", "O2", "P1", "P10", "P2", "P3", "P4", "P5", "P6",
            "P7", "P8", "P9", "PO3", "PO4", "PO5", "PO6", "PO7", "PO8", "POz", "Pz", "T7", "T8", "TP7", "TP8")
SPARSE, WIDE, SHUFFLED, INCREMENT = ('eegpt_18_leads', 'eegpt_54_leads', 'eegpt_shuffled_extra_ids', 'extra_lead_increment')
VIEWS = (SPARSE, WIDE, SHUFFLED, INCREMENT)
ARMS = (BASE, *VIEWS)
PAIRS = (*((BASE, arm) for arm in VIEWS), (SPARSE, WIDE), (SHUFFLED, WIDE), (SPARSE, INCREMENT))
FOLD_FILE = 'eegpt-montage-arousal.json'
SPARSE_REPORT_SHA = 'b8be453230c8684084aeab445345b0027e014096e4de9ad534284e342fcc61e9'
SHUFFLE_SEED = 9142
TRAINED = set(VOCABULARY) - {'AF7', 'AF8', 'PO5', 'PO6'}
SOURCE_RATE, WINDOW_SECONDS = 128, 9.5
SAMPLES = round(SOURCE_RATE * WINDOW_SECONDS)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, action='append', required=True)
    for key in ('reve', 'timestral', 'provenance', 'roster', 'best', 'cold-support', 'matched', 'encoder',
                'waveforms', 'sparse', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--panel', choices=PANELS)
    parser.add_argument('--fold', type=int, choices=range(1, OUTER_FOLDS + 1))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--waveform-receipt', type=Path, help='SHA-256 receipt from a completed local generation stage.')
    parser.add_argument('--parent-receipt', type=Path, help='SHA-256 receipt from a completed local generation stage.')
    args = parser.parse_args()
    if tuple(path.name for path in args.data) != PANELS or (args.panel is None) != (args.fold is None):
        parser.error('Pass all four original panels in order, and choose a panel and fold together for a smoke run.')
    args.waveform_sha = args.waveform_receipt.read_text().strip() if args.waveform_receipt else WAVEFORM_SHA
    args.sparse_report_sha = args.parent_receipt.read_text().strip() if args.parent_receipt else SPARSE_REPORT_SHA
    return args


def get_extra(path, onsets, leads):
    features = np.empty((len(onsets), len(leads), SAMPLES), dtype=np.float32)
    with EdfReader(str(path)) as reader:
        names, limits = reader.getSignalLabels(), reader.getNSamples()
        for column, lead in enumerate(leads):
            if names.count(lead) != 1:
                raise ValueError('All additional pretrained leads must appear exactly once in the certified recording.')
            channel = names.index(lead)
            unit = reader.getPhysicalDimension(channel).strip().replace('µ', 'u').replace('μ', 'u')
            if unit != 'uV':
                raise ValueError('Additional EEG leads must use the same microvolt units.')
            rate = reader.getSampleFrequency(channel)
            count = round(rate * WINDOW_SECONDS)
            for i, onset in enumerate(onsets):
                start = round(onset * rate)
                if count < 2 or start < 0 or start + count > limits[channel]:
                    raise ValueError('Every fixed window must fit inside the original recording.')
                vector = reader.readSignal(channel, start, count)
                if len(vector) != count or not np.isfinite(vector).all() or np.ptp(vector) == 0.:
                    raise ValueError('An additional EEG window is unavailable.')
                features[i, column] = vector if count == SAMPLES else resample(vector, SAMPLES)
    return features


def prepare_wide(signal, reference_count):
    sampled = resample_poly(signal[..., :4 * SOURCE_RATE], 2, 1, axis=-1)
    shared_reference = sampled[:, :reference_count].mean(axis=1, keepdims=True)
    adjusted = (sampled - shared_reference) / 1000.
    patches = adjusted.reshape(len(adjusted), adjusted.shape[1], 16, PATCH).transpose(0, 2, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(patches[:, PATCH_INDICES]))


@torch.inference_mode()
def wide_embeddings(model, patches, ids, shuffled, sketch):
    signals = (model(patches, index).mean(dim=1).numpy() @ sketch for index in (ids, shuffled))
    return np.stack(tuple(signals), axis=1)


def sparse_archive(path, card, rows):
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive['identity'].item())
        vectors = archive['features']
    if (card['checkpoint_sha256'] != file_hash(path) or card['trials_sha256'] != trial_digest(rows)
            or card['features_sha256'] != sha256(vectors.tobytes()).hexdigest()
            or identity != {k: value for k, value in card.items() if k != 'checkpoint_sha256'}
            or (card['revision'], card['weights_sha256'], card['views']) != (REVISION, WEIGHTS_SHA, list(PATCH_VIEWS))):
        raise ValueError('The 18-lead control must be the independently verified EEGPT checkpoint.')
    return vectors[:, PATCH_VIEWS.index(FROZEN)]


def collect(args, original, sources, parent):
    wave = checked_json(args.waveforms / 'manifest.json', args.waveform_sha)
    metadata = wave['configuration']
    if (metadata['recordings_provenance_sha256'] != sources['recordings_sha256']
            or (metadata['sample_rate'], metadata['window_seconds']) != (SOURCE_RATE, WINDOW_SECONDS)):
        raise ValueError('Use the certified mirror recording and waveform manifest.')
    sparse = metadata['channels'][:18]
    extra = [lead for lead in FULL_EEG if lead not in sparse and lead.upper() in TRAINED]
    if len(extra) != 36 or not all(name.upper() in TRAINED for name in sparse):
        raise ValueError('Use the measured overlap with the EEGPT pretraining montage.')
    full = sparse + extra
    ids = np.asarray([VOCABULARY.index(lead.upper()) for lead in full])
    permutation = np.random.default_rng(SHUFFLE_SEED).permutation(ids[18:])
    shuffled = np.r_[ids[:18], permutation]
    channels, control_ids = torch.from_numpy(ids), torch.from_numpy(shuffled)
    sketch = projection(4 * WIDTH)
    evidence = {'reference_leads': sparse, 'extra_leads': extra, 'wide_lead_ids': ids.tolist(),
                'control_lead_ids': shuffled.tolist(), 'shuffle_seed': SHUFFLE_SEED, 'weights_sha256': WEIGHTS_SHA,
                'model_revision': REVISION, 'patch_indices': list(PATCH_INDICES), 'waveform_manifest_sha256': args.waveform_sha,
                'projection_sha256': sha256(sketch.tobytes()).hexdigest(), 'batch_size': BATCH, 'version': 1}
    results = {view: np.empty((len(original), SKETCH)) for view in VIEWS}
    original_panels = {item['panel']: item for item in parent['configuration']['feature_checkpoints']}
    roots = {path.name: path for path in args.data}
    receipts, frozen = [], None
    for panel, rows in original.groupby('panel', sort=False):
        old = original_panels[panel]
        selected = sparse_archive(args.sparse / 'features' / f'{panel}.npz', old, rows)
        path = args.out / 'features' / f'{panel}.npz'
        identity = {**evidence, 'panel': panel, 'trials_sha256': trial_digest(rows), 'rows': len(rows),
                    'recordings_sha256': sources['recordings_sha256'], 'sparse_checkpoint_sha256': old['checkpoint_sha256'],
                    'raw_sha256': wave['panels'][panel]['sha256']}
        if not path.exists():
            if frozen is None:
                _, frozen = models_from_weights(args.weights)
            original_wave, available = verified_panel(args.waveforms, wave, rows)
            if not available[:, :18].all():
                raise ValueError('Every sparse lead must be measured for the common reference.')
            signal = np.empty((len(rows), len(full), SAMPLES), np.float32)
            signal[:, :18] = original_wave[:, :18]
            by_recording = tuple(rows.groupby('participant', sort=False))

            def extract(member):
                person, frame = member
                raw = roots[panel] / f'PREPROCESSED/{person}/{person}_day-1_task-emotion-video_multimodal.bdf'
                return rows.index.get_indexer(frame.index), get_extra(raw, frame['onset'], extra)

            with ThreadPoolExecutor(max_workers=3) as pool:
                for stage, (order, data) in enumerate(pool.map(extract, by_recording), 1):
                    signal[order, 18:] = data
                    if stage % 8 == 0 or stage == len(by_recording):
                        emit('eegpt_montage_recordings', panel=panel, completed=stage, total=len(by_recording))
            packed = np.empty((len(rows), 2, SKETCH), np.float32)
            for i in range(0, len(rows), BATCH):
                chunk = slice(i, i+BATCH)
                patches = prepare_wide(signal[chunk], 18)
                if i == 0 and not torch.equal(patches[:, :, :18], prepare(signal[chunk, :18])):
                    raise ValueError('The common lead inputs must match the original 18-lead control.')
                packed[chunk] = wide_embeddings(frozen, patches, channels, control_ids, sketch)
                if i % (BATCH * 6) == 0 or chunk.stop >= len(rows):
                    emit('eegpt_montage_embedding', panel=panel, completed=min(chunk.stop, len(rows)), total=len(rows))
            identity['wide_sha256'] = sha256(packed.tobytes()).hexdigest()

            def store(pending):
                with pending.open('wb') as stream:
                    np.savez_compressed(stream, identity=json.dumps(identity, sort_keys=True), features=packed)

            write_atomic(path, store)
        elif not args.resume:
            raise FileExistsError(f'Use --resume to verify {path}.')
        with np.load(path, allow_pickle=False) as archive:
            saved, packed = json.loads(archive['identity'].item()), archive['features']
        identity['wide_sha256'] = sha256(packed.tobytes()).hexdigest()
        if (saved != identity or packed.shape != (len(rows), 2, SKETCH)
                or packed.dtype != np.float32 or not np.isfinite(packed).all()):
            raise ValueError('Wide EEGPT features must match the verified signals and spatial controls.')
        results[SPARSE][rows.index] = selected
        results[WIDE][rows.index], results[SHUFFLED][rows.index] = packed[:, 0], packed[:, 1]
        results[INCREMENT][rows.index] = packed[:, 0].astype(float) - selected
        receipts.append({**identity, 'checkpoint_sha256': file_hash(path)})
    return results, receipts


def replay_fold(args, original, features, panel, group, fold, proof, checksums, config, scores):
    name = panel['panel'].iloc[0]
    relative = Path(name) / f'fold_{fold}'
    seed = OUTER_SEED + fold
    roots = {'best': args.best, 'cold': args.cold_support, 'matched': args.matched, 'encoder': args.encoder}
    best, cold, matched, encoder = (checked_json(roots[label] / relative / FILES[label], checksums[label]) for label in FILES)
    sparse_run = checked_json(args.sparse / relative / 'eegpt-arousal.json', checksums['sparse'])
    who, clips = joint_masks(panel, group, np.random.default_rng(seed))
    held = panel.loc[who].assign(held_clip=clips[who])
    fit = original.loc[~original['participant'].isin(group) & ~original['clip'].isin(panel.loc[clips, 'clip'])]
    scope = {'panel': name, 'fold': fold, 'held_sha256': trial_digest(held),
             'holdout_mask_sha256': sha256(held['held_clip'].to_numpy()).hexdigest()}
    reference = best['forecasts'][SELECTED]
    fit_hash = trial_digest(fit)
    if (any(proof[key] != value or any(model['identity'][key] != value for model in (best, cold, matched, encoder))
            for key, value in scope.items()) or matched['identity']['waveform_fit_sha256'] != fit_hash
            or encoder['identity']['fit_sha256'] != fit_hash
            or encoder['identity']['source_checkpoints'] != {key: checksums[key] for key in ('best', 'cold', 'matched')}
            or any(reference != archive['forecasts'][BASE] for archive in (cold, matched, encoder))):
        raise ValueError('Use the original HABS participant and clip holdouts and verified donor replays.')
    episodes, donor_sha = load_verified_donor_episodes(args, relative, fit, seed, best, matched, encoder)
    fit_ids = set(fit.index)
    if any(not fit_ids.issuperset(row['support'] + row['query']) for row in episodes):
        raise ValueError('The donor fit must exclude held participants and clips.')
    normalized, energy = normalize_by_participant_energy(features, fit)
    models = fit_donor_ridge(original, episodes, normalized)
    coeff = {arm: np.asarray(model['coefficients']) for arm, model in models.items()}
    forecasts = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    position = people = rank_pairs = 0
    for _, member in held.groupby('participant', sort=False):
        support, query = later_queries(member)
        if query.empty:
            continue
        use = slice(position, position + len(query))
        for n in BUDGETS:
            base = np.asarray(reference[n][use])
            predicted = {BASE: base}
            for arm, values in normalized.items():
                contrast = support_centered_features(values, support.index[:n], query.index)
                correction = (contrast @ coeff[arm]).clip(-MAX_SHIFT, MAX_SHIFT)
                predicted[arm] = (base + correction).clip(1., 9.)
            for arm, values in predicted.items():
                scores[arm][n].append(score_participant(query, values))
                forecasts[arm][n].extend(values.tolist())
        position = use.stop
        people += 1
        rank_pairs += scores[BASE][0][-1]['pairs']
    if forecasts[SPARSE] != sparse_run['forecasts'][FROZEN]:
        raise ValueError('The matched 18-lead forecasts must replay exactly.')
    if (position, people, rank_pairs) != (proof['queries'], proof['people'], proof['ranking_pairs']) or forecasts[BASE] != reference:
        raise ValueError('Every budget must score the original later-query roster and ranking pairs.')
    path = args.out / relative / FOLD_FILE
    identity = {**config, **scope, 'fit_sha256': fit_hash, 'source_checkpoints': checksums, 'donor_checkpoints': donor_sha}
    save_or_verify(path, {'identity': identity, 'models': models, 'forecasts': forecasts,
                          'within_person_energy': energy}, args.resume)
    summary = {'panel': name, 'fold': fold, 'people': people, 'queries': position, 'donor_people': len(episodes),
               'donor_queries': sum(len(row['query']) for row in episodes),
               'checkpoint_sha256': file_hash(path)}
    emit('eegpt_montage_fold', **summary)
    return summary


def main():
    args = parse_args()
    original, _, proof, sources = load_sources(args)
    roots = {'best': args.best, 'cold': args.cold_support, 'matched': args.matched, 'encoder': args.encoder}
    paths = {name: root / 'results.json' for name, root in roots.items()}
    hashes = {name: file_hash(path) for name, path in paths.items()}
    reports = {name: json.loads(path.read_text()) for name, path in paths.items()}
    expected = {'sources': sources, 'budgets': list(BUDGETS), 'fixed_benchmark_ratings': SHOTS}
    if (any(report['configuration'][key] != value for report in reports.values() for key, value in expected.items())
            or reports['encoder']['configuration']['source_reports'] != {key: hashes[key] for key in ('best', 'cold', 'matched')}):
        raise ValueError('Replay the verified portable and matched donor forecasts first.')
    index = {name: {(row['panel'], row['fold']): row['checkpoint_sha256'] for row in report['fold_audit']}
             for name, report in reports.items()}
    if any(item.keys() != proof.keys() for item in index.values()):
        raise ValueError('All prior reports must cover the original participant and clip splits.')
    parent = checked_json(args.sparse / 'results.json', args.sparse_report_sha)
    conf = parent['configuration']
    if any(conf[key] != value for key, value in expected.items()) or conf['source_reports'] != hashes:
        raise ValueError('Require the independently verified 18-lead experiment and its original training scopes.')
    index['sparse'] = {(item['panel'], item['fold']): item['checkpoint_sha256'] for item in parent['fold_audit']}
    if index['sparse'].keys() != proof.keys():
        raise ValueError('Require all original 18-lead holdouts.')
    features, receipts = collect(args, original, sources, parent)
    config = {**expected, 'source_reports': hashes, 'feature_checkpoints': receipts,
              'ridge': RIDGE, 'max_shift': MAX_SHIFT, 'sparse_report_sha256': args.sparse_report_sha, 'version': 1}
    scores = {arm: [[] for _ in BUDGETS] for arm in ARMS}
    folds = []
    for name, panel in original.groupby('panel', sort=False):
        for fold, held in enumerate(participant_groups(panel, OUTER_SEED), 1):
            key = name, fold
            if args.panel is None or (args.panel, args.fold) == key:
                checks = {label: item[key] for label, item in index.items()}
                folds.append(replay_fold(args, original, features, panel, held, fold, proof[key], checks, config, scores))
    tables = {arm: [pd.DataFrame(people) for people in results] for arm, results in scores.items()}
    metrics = {str(n): {f'{arm}_vs_{ref}': paired_results(tables[ref][n], tables[arm][n]) for ref, arm in PAIRS}
               for n in BUDGETS}
    if args.panel is None:
        six = metrics[str(SHOTS)][f'{WIDE}_vs_{BASE}']
        if (len(folds), six['people'], six['trials'], six['non_tied_distinct_clip_pairs']) != (20, 77, 341, 793) or sum(
                row['donor_queries'] for row in folds) != 5987 or sum(row['donor_people'] for row in folds) != 1388:
            raise ValueError('Keep all fixed benchmark and matched donor trials.')
    filename = 'results.json' if args.panel is None else f'smoke-{args.panel}-{args.fold}.json'
    save_or_verify(args.out / filename, {'configuration': config, 'fold_audit': folds, 'budget_metrics': metrics}, args.resume)


if __name__ == "__main__":
    main()
