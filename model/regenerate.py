"""Build private HABS waveform, encoder and forecast artifacts from the fixed Day 1 panels."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

MODEL = Path(__file__).resolve().parent
ROOT = MODEL.parent
PANELS = ('earlier_calibration', 'replay', 'replay_remainder', 'unallocated')
STAGES = ('inputs', 'reve', 'timestral', 'donors', 'extra-reve', 'extra-timestral', 'waveforms',
          'onset', 'end', 'semantic', 'portable', 'cold', 'matched', 'encoder', 'sparse', 'montage')
FOLD_STAGES = STAGES[9:]


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def publish(path, text):
    if path.exists() and path.read_text() != text:
        raise ValueError(f'{path} already identifies different inputs or outputs. Use a fresh private directory.')
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(text)
    tmp.replace(path)


def stage_inputs(data, work):
    manifest = json.loads((ROOT / 'benchmark/benchmark.json').read_text())
    matched = []
    for name in PANELS:
        root = data / name
        if digest(root / 'labels_train.csv') != manifest['labels_sha256']:
            raise ValueError(f'Unexpected labels for {name}')
        files = sorted(root.glob('PREPROCESSED/P*/*_day-1_task-emotion-video_multimodal.bdf'))
        entries = [dict(path=p.relative_to(root).as_posix(), bytes=p.stat().st_size, sha256=digest(p)) for p in files]
        if sorted(e['sha256'] for e in entries) != sorted(manifest['recording_sha256'][name]):
            raise ValueError(f'The {name} panel must match every approved recording digest exactly once.')
        matched.extend(entries)
    bucket = os.environ.get('HABS_SOURCE_BUCKET')
    receipt = work / 'provenance.json'
    if receipt.is_file():
        bucket = json.loads(receipt.read_text())['bucket']
    source = dict(bucket=bucket, revision=manifest['revision'], labels_sha256=manifest['labels_sha256'])
    files = {'provenance': dict(source, canonical_repo=manifest['canonical_repo'], matched=matched),
             'labels': dict(source, dataset=manifest['canonical_repo']),
             'roster': dict(trial_sha256=manifest['trial_sha256'], fold_roster=manifest['folds'])}
    for name, value in files.items():
        publish(work / f'{name}.json', json.dumps(value, indent=2) + '\n')


def command(stage, data, work, assets):
    replay = work / 'replay'
    data_args = [arg for panel in PANELS for arg in ('--data', data / panel)]
    source = ['--provenance', work / 'provenance.json']
    original = [*data_args, *source, '--roster', work / 'roster.json',
                '--reve', replay / 'reve.npz', '--timestral', replay / 'timestral.npz']
    expanded = [*original, '--donors', work / 'donors', '--extra-reve', work / 'extra-reve',
                '--extra-timestral', work / 'extra-timestral', '--clip-model', assets / 'clip']
    calibrated = [*expanded, '--semantic', work / 'semantic', '--onset', work / 'onset', '--end', work / 'end']
    best = ['--best', replay / 'portable']
    cold = ['--cold-support', work / 'cold']
    matched = ['--matched', work / 'matched']
    eegpt = [*original, *best, *cold, *matched, '--encoder', work / 'encoder']
    waves = ['--waveforms', work / 'waveforms', '--weights', assets / 'eegpt/model.safetensors']
    windows = [*data_args, *source, '--labels-source', work / 'labels.json']
    frozen = [*data_args, '--model', assets / 'reve', '--positions', assets / 'positions', '--device', 'cpu']
    if stage.startswith('extra-'):
        kind = stage.removeprefix('extra-')
        return 'encode_expanded_frozen_donors', ['--donors', work / 'donors', '--models', assets,
            '--original', replay / f'{kind}.npz', '--encoder', kind, '--out', work / stage]
    stages = {
        'reve': ('extract_reve_arousal', [*frozen, '--batch-size', 32, '--out', replay / 'reve.npz']),
        'timestral': ('extract_reve_arousal', [*frozen, '--timestral-model', assets / 'timestral',
                     '--batch-size', 16, '--out', replay / 'timestral.npz']),
        'donors': ('stage_expanded_frozen_donors', ['--labels', data / PANELS[0] / 'labels_train.csv',
                   '--reference', work / 'provenance.json', '--out', work / stage]),
        'waveforms': ('raw_habs_windows', [*windows, '--out', work / stage]),
        'onset': ('stage_short_waveforms', [*windows, '--edge', 'onset', '--onset-archive', work / 'waveforms', '--out', work / stage]),
        'end': ('stage_short_waveforms', [*windows, '--edge', 'end', '--onset-archive', work / 'onset', '--out', work / stage]),
        'semantic': ('semantic_residual_arousal', [*expanded, '--out', work / stage]),
        'portable': ('replay_best_arousal', [*calibrated, '--out', replay / stage]),
        'cold': ('monotone_calibration_arousal', [*calibrated, *best, '--out', work / stage]),
        'matched': ('matched_offset_arousal', [*calibrated, *best, *cold, '--out', work / stage]),
        'encoder': ('matched_encoder_calibration_arousal', [*calibrated, *best, *cold, *matched, '--out', work / stage]),
        'sparse': ('eegpt_arousal', [*eegpt, *waves, '--out', replay / stage]),
        'montage': ('eegpt_montage_arousal', [*eegpt, *waves, '--sparse', replay / 'sparse', '--out', replay / stage]),
    }
    return stages[stage]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--data-dir', type=Path, required=True, help='Read-only four-panel mirror staged by benchmark.stage')
    p.add_argument('--work-dir', type=Path, required=True, help='Private directory outside the data mount and Git checkout')
    p.add_argument('--assets-dir', type=Path, required=True, help='Local copies of the pinned pretrained assets')
    p.add_argument('--smoke', action='store_true', help='Run replay panel, fold 1 only (forecast stages)')
    p.add_argument('--resume', action='store_true', help='Reuse and verify private stage outputs')
    p.add_argument('--print-command', action='store_true', help='Print native invocation without reading data or running a stage')
    args = p.parse_args()
    stage = args.stage
    data, work, assets = (v.resolve() for v in (args.data_dir, args.work_dir, args.assets_dir))
    if work.is_relative_to(ROOT) or work.is_relative_to(data) or data.is_relative_to(work):
        p.error('Choose separate data and private work directories, with private work outside this checkout.')
    if args.smoke and stage not in FOLD_STAGES:
        p.error('--smoke selects an outer fold in a forecast stage.')
    if stage == 'inputs':
        if not args.print_command:
            stage_inputs(data, work)
        return
    name, flags = command(stage, data, work, assets)
    sources = MODEL / 'native'
    script = MODEL / f'{name}.py'
    if not script.exists():
        script = sources / f'{name}.py'
    if args.resume and stage not in ('donors', 'extra-reve', 'extra-timestral'):
        flags.append('--resume')
    if args.smoke:
        flags.extend(['--panel', 'replay', '--fold', 1])
    if stage in ('sparse', 'montage'):
        flags.extend(['--waveform-receipt', work / 'waveforms/manifest.sha256'])
    if stage == 'montage':
        flags.extend(['--parent-receipt', work / 'replay/sparse/results.sha256'])
    argv = list(map(str, (sys.executable, '-B', script, *flags)))
    print(shlex.join(argv), flush=True)
    if args.print_command:
        return
    if stage in ('reve', 'timestral', 'extra-reve', 'extra-timestral'):
        sys.path.insert(0, str(ROOT))
        from benchmark.assets import REVE_MODEL, REVE_POSITIONS
        snapshots = [('reve', REVE_MODEL), ('positions', REVE_POSITIONS)]
        if 'timestral' in stage:
            snapshots.append(('timestral', {
                'config.json': '0cdf44b8ea981191de53078e0a5ecbbd437046bd939a546d5dbe17868f71281f',
                'model.safetensors': 'dfc83c6220937ce5fc6687b35a4df94cd25e28a2cfe6fb92a23dad6301b2015d',
            }))
        for folder, hashes in snapshots:
            if any(digest(assets / folder / file) != expected for file, expected in hashes.items()):
                raise ValueError(f'{folder} must match its pinned checkpoint and configuration.')
    (work / 'replay').mkdir(exist_ok=True, parents=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(MODEL), str(sources), str(ROOT), *filter(None, [os.environ.get('PYTHONPATH')])]),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    subprocess.run(argv, env=env, cwd=work, check=True)
    if stage == 'waveforms':
        path = work / stage / 'manifest.json'
    elif stage in ('portable', 'sparse', 'montage') and not args.smoke:
        path = work / 'replay' / stage / 'results.json'
    else:
        return
    publish(path.with_suffix('.sha256'), digest(path) + '\n')


if __name__ == '__main__':
    main()
