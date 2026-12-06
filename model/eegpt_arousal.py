"""Test frozen EEGPT patch features on the fixed HABS arousal benchmark."""

import argparse
from collections import OrderedDict
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd
from pyedflib import EdfReader
from safetensors.torch import load
from scipy.signal import resample_poly
import torch
from torch import nn
from torch.nn import functional as F
from benchmark.protocol import OUTER_FOLDS, SEED as OUTER_SEED, joint_masks
from benchmark.protocol import later_queries
from compare_stimulus_encoders import paired_results
from eegpt_calibration import (
    BASE, FILES, MAX_SHIFT, RIDGE, WAVEFORM_SHA, fit_donor_ridge, load_verified_donor_episodes,
    normalize_by_participant_energy, support_centered_features,
)
from finetune_arousal import emit, save_or_verify, write_atomic
from frozen_sensor_arousal import trial_digest
from ordinal_sensor_likelihood_arousal import PANELS, load_sources, score_participant
from pooled_reve_meta_arousal import SHOTS, participant_groups
from raw_sensor_residual_arousal import verified_panel
from restricted_supervised_encoder import SELECTED
from benchmark.protocol import BUDGETS
from benchmark.recordings import checked_json, checksum as file_hash
REVISION = '219dd7b2d1e294007ea88b0a4dfec73b90bd2b6e'
WEIGHTS_SHA = 'fb34c20609983324679b9534f9d17a2289a232d0276dd2b8b7d5b088f876f621'
WEIGHTS_SIZE = 101160080
WEIGHTS_URL = f'https://huggingface.co/braindecode/eegpt-pretrained/resolve/{REVISION}/model.safetensors'
VOCABULARY = ('FP1 FPZ FP2 AF7 AF3 AF4 AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8'
              ' T7 C5 C3 C1 CZ C2 C4 C6 T8 TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8'
              ' PO7 PO5 PO3 POZ PO4 PO6 PO8 O1 OZ O2').split()
RANDOM, FROZEN, CHANGE, INTERLEAVED = ('random_eegpt', 'frozen_eegpt', 'eegpt_early_late', 'eegpt_interleaved')
PATCH_VIEWS = (RANDOM, FROZEN, CHANGE, INTERLEAVED)
REVE, TIMESTRAL = 'projected_reve', 'projected_timestral'
VIEWS = (*PATCH_VIEWS, REVE, TIMESTRAL)
ARMS = (BASE, *VIEWS)
PAIRS = (*((BASE, arm) for arm in VIEWS), (RANDOM, FROZEN), (INTERLEAVED, CHANGE),
         (REVE, FROZEN), (TIMESTRAL, FROZEN))
WIDTH, PATCH, SKETCH, SEED, BATCH, THREADS = 512, 64, 96, 3407, 16, 4
PATCH_INDICES = tuple(range(0, 16, 2))
FOLD_FILE = 'eegpt-arousal.json'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, action='append', required=True)
    for key in ('reve', 'timestral', 'provenance', 'roster', 'best', 'cold-support', 'matched', 'encoder',
                'waveforms', 'out'):
        parser.add_argument(f'--{key}', type=Path, required=True)
    parser.add_argument('--weights', type=Path, help='Optional local copy of the pinned EEGPT safetensors.')
    parser.add_argument('--panel', choices=PANELS)
    parser.add_argument('--fold', type=int, choices=range(1, OUTER_FOLDS + 1))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--waveform-receipt', type=Path, help='SHA-256 receipt from a completed local generation stage.')
    args = parser.parse_args()
    if tuple(path.name for path in args.data) != PANELS or (args.panel is None) != (args.fold is None):
        parser.error('Pass all four original panels in order, and choose a panel and fold together for a smoke run.')
    args.waveform_sha = args.waveform_receipt.read_text().strip() if args.waveform_receipt else WAVEFORM_SHA
    return args


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.proj = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        shape = x.shape
        q, k, v = self.qkv(x).reshape(*shape[:2], 3, 8, WIDTH // 8).permute(2, 0, 3, 1, 4).unbind()
        mixed = F.scaled_dot_product_attention(q, k, v)
        return self.proj(mixed.transpose(1, 2).reshape(shape))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.norm2 = nn.LayerNorm(WIDTH, eps=1e-6)
        self.attn = Attention()
        self.mlp = nn.Sequential(OrderedDict(fc1=nn.Linear(WIDTH, 4 * WIDTH), activation=nn.GELU(),
                                             fc2=nn.Linear(4 * WIDTH, WIDTH)))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class EEGPTPatches(nn.Module):
    """Inference-only target encoder adapted from Braindecode EEGPT under BSD-3."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Sequential(OrderedDict(proj=nn.Conv2d(1, WIDTH, kernel_size=(1, PATCH))))
        self.chan_embed = nn.Embedding(len(VOCABULARY), WIDTH)
        self.blocks = nn.Sequential(*(Block() for _ in range(8)))
        self.summary_token = nn.Parameter(torch.empty((1, 4, WIDTH)))
        self.norm = nn.LayerNorm(WIDTH, eps=1e-6)
        self.initialize()

    @torch.no_grad()
    def initialize(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(module.weight, std=.02)
                nn.init.zeros_(module.bias)
        nn.init.normal_(self.chan_embed.weight, std=.02)
        nn.init.trunc_normal_(self.summary_token, std=.02)
        for layer, block in enumerate(self.blocks, 1):
            block.attn.proj.weight.div_(np.sqrt(2 * layer))
            block.mlp.fc2.weight.div_(np.sqrt(2 * layer))

    def forward(self, patches, channels):
        batch, times, leads, samples = patches.shape
        # Each spatial attention block processes one temporal patch independently.
        merged = patches.reshape(batch * times, leads, samples)
        tokens = self.patch_embed(merged[:, None]).squeeze(-1).transpose(1, 2)
        tokens = tokens + self.chan_embed(channels)
        tokens = torch.cat((tokens, self.summary_token.expand(len(tokens), -1, -1)), dim=1)
        summaries = self.norm(self.blocks(tokens)[:, -4:])
        return summaries.reshape(batch, times, 4 * WIDTH)


def models_from_weights(path):
    emit('eegpt_weights_loading', revision=REVISION, expected_bytes=WEIGHTS_SIZE)
    if path is None:
        with urlopen(WEIGHTS_URL, timeout=120) as response:
            raw = response.read(WEIGHTS_SIZE + 1)
    else:
        with path.open('rb') as stream:
            raw = stream.read(WEIGHTS_SIZE + 1)
    if len(raw) != WEIGHTS_SIZE or sha256(raw).hexdigest() != WEIGHTS_SHA:
        raise ValueError('EEGPT weights must match the pinned Braindecode safetensors.')
    released = load(raw)
    torch.set_num_threads(THREADS)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        random, frozen = EEGPTPatches().eval(), EEGPTPatches().eval()
    prefix = 'target_encoder.'
    frozen.load_state_dict({key.removeprefix(prefix): value for key, value in released.items() if key.startswith(prefix)})
    emit('eegpt_weights_verified', sha256=WEIGHTS_SHA)
    return random, frozen


def eeg_units(data, original, names):
    lookup = {root.name: root for root in data}
    for panel, person in original.groupby(['panel', 'participant'], sort=False).groups:
        path = lookup[panel] / f'PREPROCESSED/{person}/{person}_day-1_task-emotion-video_multimodal.bdf'
        with EdfReader(str(path)) as reader:
            labels = reader.getSignalLabels()
            units = {reader.getPhysicalDimension(labels.index(name)).strip().replace('µ', 'u').replace('μ', 'u')
                     for name in names if labels.count(name) == 1}
            if units != {'uV'} or not all(labels.count(name) == 1 for name in names):
                raise ValueError('The original EEG leads must be unique and measured in microvolts.')


def prepare(signal):
    microvolts = np.asarray(signal[:, :, :4 * 128], dtype=np.float32)
    resampled = resample_poly(microvolts, 2, 1, axis=-1)
    volts_scaled = (resampled - resampled.mean(axis=1, keepdims=True)) / 1000.
    patches = volts_scaled.reshape(len(signal), resampled.shape[1], 16, PATCH).transpose(0, 2, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(patches[:, PATCH_INDICES]))


def projection(width):
    return np.random.default_rng(SEED).standard_normal((width, SKETCH), dtype=np.float32) / np.sqrt(SKETCH)


@torch.inference_mode()
def embed(x, channels, models, sketch):
    random, frozen = (model(x, channels) for model in models)
    chronological = frozen[:, 4:].mean(dim=1) - frozen[:, :4].mean(dim=1)
    interleaved = frozen[:, 1::2].mean(dim=1) - frozen[:, ::2].mean(dim=1)
    summary = torch.stack((random.mean(dim=1), frozen.mean(dim=1), chronological, interleaved), dim=1)
    return summary.numpy() @ sketch


def collect(args, original, encoders, sources):
    wave = checked_json(args.waveforms / 'manifest.json', args.waveform_sha)
    metadata = wave['configuration']
    if (metadata['recordings_provenance_sha256'] != sources['recordings_sha256']
            or (metadata['sample_rate'], metadata['window_seconds']) != (128, 9.5)):
        raise ValueError('Use the verified original 128 Hz HABS waveform windows.')
    names = metadata['channels'][:18]
    eeg_units(args.data, original, names)
    channels = torch.tensor([VOCABULARY.index(name.upper()) for name in names])
    sketch = projection(4 * WIDTH)
    config = {'waveform_manifest_sha256': args.waveform_sha, 'recordings_sha256': sources['recordings_sha256'],
              'revision': REVISION, 'weights_sha256': WEIGHTS_SHA, 'target_rate': 256, 'channels': names,
              'unit': 'microvolts', 'amplitude_divisor': 1000, 'common_average_reference': True,
              'patch_samples': PATCH, 'patch_indices': list(PATCH_INDICES), 'window_seconds': 4,
              'batch_size': BATCH, 'threads': THREADS, 'torch_version': str(torch.__version__),
              'projection_sha256': sha256(sketch.tobytes()).hexdigest(), 'feature_width': SKETCH,
              'views': list(PATCH_VIEWS), 'seed': SEED, 'version': 1}
    result = np.empty((len(original), len(PATCH_VIEWS), SKETCH), np.float32)
    models, receipts = None, []
    for panel, rows in original.groupby('panel', sort=False):
        path = args.out / 'features' / f'{panel}.npz'
        identity = {**config, 'panel': panel, 'rows': len(rows), 'trials_sha256': trial_digest(rows),
                    'raw_sha256': wave['panels'][panel]['sha256']}
        if not path.exists():
            if models is None:
                models = models_from_weights(args.weights)
            signal, valid = verified_panel(args.waveforms, wave, rows)
            if not valid[:, :18].all():
                raise ValueError('Every fixed trial needs the measured EEG leads.')
            features = np.empty((len(rows), len(PATCH_VIEWS), SKETCH), np.float32)
            for start in range(0, len(rows), BATCH):
                chunk = slice(start, start + BATCH)
                features[chunk] = embed(prepare(signal[chunk, :18]), channels, models, sketch)
                if start % (BATCH * 6) == 0 or chunk.stop >= len(rows):
                    emit('eegpt_embedding', panel=panel, completed=min(chunk.stop, len(rows)), total=len(rows))
            identity['features_sha256'] = sha256(features.tobytes()).hexdigest()

            def save(pending):
                with pending.open('wb') as stream:
                    np.savez_compressed(stream, identity=json.dumps(identity, sort_keys=True), features=features)

            write_atomic(path, save)
        elif not args.resume:
            raise FileExistsError(f'Use --resume to verify {path}.')
        with np.load(path, allow_pickle=False) as archive:
            saved, features = json.loads(archive['identity'].item()), archive['features']
        identity['features_sha256'] = sha256(features.tobytes()).hexdigest()
        if (saved != identity or features.shape != (len(rows), len(PATCH_VIEWS), SKETCH)
                or features.dtype != np.float32 or not np.isfinite(features).all()):
            raise ValueError('EEGPT features must replay from the same model, raw trials and layout.')
        result[rows.index] = features
        receipts.append({**identity, 'checkpoint_sha256': file_hash(path)})
    controls = {name: (encoders[kind] @ projection(encoders[kind].shape[1])).astype(float)
                for name, kind in ((REVE, 'reve'), (TIMESTRAL, 'timestral'))}
    control_hashes = {name: sha256(values.tobytes()).hexdigest() for name, values in controls.items()}
    return {**{name: result[:, i].astype(float) for i, name in enumerate(PATCH_VIEWS)}, **controls}, receipts, control_hashes


def replay_fold(args, original, features, panel, group, fold, proof, checksums, config, scores):
    name = panel['panel'].iloc[0]
    relative = Path(name) / f'fold_{fold}'
    seed = OUTER_SEED + fold
    roots = {'best': args.best, 'cold': args.cold_support, 'matched': args.matched, 'encoder': args.encoder}
    best, cold, matched, encoder = (checked_json(roots[label] / relative / FILES[label], checksums[label]) for label in FILES)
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
    if (position, people, rank_pairs) != (proof['queries'], proof['people'], proof['ranking_pairs']) or forecasts[BASE] != reference:
        raise ValueError('Every budget must score the original later-query roster and ranking pairs.')
    path = args.out / relative / FOLD_FILE
    identity = {**config, **scope, 'fit_sha256': fit_hash, 'source_checkpoints': checksums, 'donor_checkpoints': donor_sha}
    save_or_verify(path, {'identity': identity, 'models': models, 'forecasts': forecasts,
                          'within_person_energy': energy}, args.resume)
    summary = {'panel': name, 'fold': fold, 'people': people, 'queries': position, 'donor_people': len(episodes),
               'donor_queries': sum(len(row['query']) for row in episodes),
               'checkpoint_sha256': file_hash(path)}
    emit('eegpt_arousal_fold', **summary)
    return summary


def main():
    args = parse_args()
    original, encoders, proof, sources = load_sources(args)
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
    features, receipts, controls = collect(args, original, encoders, sources)
    config = {**expected, 'source_reports': hashes, 'feature_checkpoints': receipts,
              'ridge': RIDGE, 'max_shift': MAX_SHIFT, 'encoder_control_sha256': controls, 'version': 1}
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
        six = metrics[str(SHOTS)][f'{FROZEN}_vs_{BASE}']
        if (len(folds), six['people'], six['trials'], six['non_tied_distinct_clip_pairs']) != (20, 77, 341, 793) or sum(
                row['donor_queries'] for row in folds) != 5987 or sum(row['donor_people'] for row in folds) != 1388:
            raise ValueError('Keep all fixed benchmark and matched donor trials.')
    filename = 'results.json' if args.panel is None else f'smoke-{args.panel}-{args.fold}.json'
    save_or_verify(args.out / filename, {'configuration': config, 'fold_audit': folds, 'budget_metrics': metrics}, args.resume)


if __name__ == "__main__":
    main()
