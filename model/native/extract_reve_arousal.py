"""Cache frozen REVE or Timestral features for the fixed HABS arousal trial rows."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from arousal_baseline import EEG
from finetune_arousal import emit, write_atomic
from finetune_reve_arousal import load_eeg_trials
from pooled_reve_meta_arousal import pool_tokens
from reve_encoder import ReveEncoder
from reve_increment_arousal import MODEL_FILES, POSITION_FILES, snapshot_hashes
from benchmark.protocol import digest as trial_digest
WIDTH = ReveEncoder.embedding_width * 3


def read_archive(path, width=WIDTH):
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
        features = archive["features"]
    if features.ndim != 2 or features.shape[1] != width or not len(features) or not np.isfinite(features).all():
        raise ValueError(f"{path} does not contain finite features of width {width}.")
    return features, identity


def save(path, identity, features):
    def write(pending):
        with pending.open("wb") as handle:
            np.savez(handle, identity=json.dumps(identity, sort_keys=True), features=features)

    write_atomic(path, write)


@torch.inference_mode()
def encode_reve(encoder, eeg, device):
    batch = torch.from_numpy(eeg).to(device)
    positions = encoder._positions.to(device).unsqueeze(0).expand(len(batch), -1, -1)
    tokens = encoder._model(batch, positions)
    if tokens.ndim != 4 or tokens.shape[:2] != (len(batch), len(EEG)) or tokens.shape[2] < 3:
        raise ValueError("Unexpected REVE channel or patch output.")
    return pool_tokens(tokens).cpu().numpy()


@torch.inference_mode()
def cache_panel(encode, width, eeg, args, identity, checkpoint):
    encoder_name = "timestral" if "timestral" in identity else "reve"
    features = np.empty((len(eeg), width), dtype=np.float32)
    start = 0
    if checkpoint.exists():
        if not args.resume:
            raise FileExistsError(f"{checkpoint} exists. Use --resume or a new output directory.")
        stored, source = read_archive(checkpoint, width)
        if source != identity or len(stored) > len(eeg):
            raise ValueError(f"{checkpoint} belongs to a different panel or model.")
        start = len(stored)
        features[:start] = stored
        emit(f"{encoder_name}_feature_checkpoint_loaded", panel=identity["panel"], trials=start, total=len(eeg))
    for left in range(start, len(eeg), args.batch_size):
        right = min(left + args.batch_size, len(eeg))
        features[left:right] = encode(eeg[left:right])
        if not np.isfinite(features[left:right]).all():
            raise ValueError("The encoder produced non-finite features.")
        save(checkpoint, identity, features[:right])
        emit(f"{encoder_name}_feature_checkpoint_saved", panel=identity["panel"], trials=right, total=len(eeg))
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, action="append", required=True, help="One staged day-1 HABS root per panel")
    parser.add_argument("--model", type=Path, required=True, help="Pinned local REVE Base snapshot")
    parser.add_argument("--positions", type=Path, required=True, help="Pinned local position-bank snapshot")
    parser.add_argument("--timestral-model", type=Path, help="Optional pinned Timestral-28M checkpoint")
    parser.add_argument("--out", type=Path, required=True, help="Completed EEG feature archive (.npz)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.out.suffix != ".npz" or args.batch_size < 1:
        parser.error("Use a .npz output and a positive batch size.")
    if len({root.name for root in args.data}) != len(args.data):
        parser.error("Each day-1 panel needs a distinct directory name.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but no CUDA device is available.")
    if args.out.exists() and not args.resume:
        raise FileExistsError(f"{args.out} exists. Use --resume or a new output directory.")

    provenance = {"model": snapshot_hashes(args.model, MODEL_FILES),
                  "positions": snapshot_hashes(args.positions, POSITION_FILES),
                  "channels": list(EEG), "pooling": "early_middle_late", "device": args.device,
                  "batch_size": args.batch_size, "version": 1}
    normalizer = ReveEncoder(args.model, args.positions, EEG)
    encoder_name = "timestral" if args.timestral_model else "reve"
    width = WIDTH
    if args.timestral_model:
        from timestral_encoder import TimestralEncoder

        model = TimestralEncoder(args.timestral_model, EEG, device=args.device)
        provenance["timestral"] = snapshot_hashes(args.timestral_model, ("config.json", "model.safetensors"))
        provenance["pooling"] = "timestral_context_early_middle_late"
        encode = model.encode_batch
        width = TimestralEncoder.embedding_width * 3
    else:
        normalizer._model.to(args.device)

        def encode(eeg):
            return encode_reve(normalizer, eeg, args.device)
    panels, vectors = [], []
    for root in args.data:
        trial_rows = load_eeg_trials(root, normalizer).assign(panel=root.name)
        eeg = np.stack(trial_rows.pop("normalized_eeg"))
        source = {**provenance, "panel": root.name, "trials": trial_digest(trial_rows),
                  "eeg_sha256": sha256(np.ascontiguousarray(eeg)).hexdigest()}
        checkpoint = args.out.parent / f"{args.out.stem}.{root.name}.checkpoint.npz"
        vectors.append(cache_panel(encode, width, eeg, args, source, checkpoint))
        panels.append(trial_rows)
        emit(f"{encoder_name}_feature_panel_complete", panel=root.name, trials=len(eeg))
    trials = pd.concat(panels, ignore_index=True)
    if trials.groupby("participant")["panel"].nunique().max() != 1:
        raise ValueError("Each participant must belong to exactly one panel.")
    identity = {**provenance, "trials": trial_digest(trials)}
    save(args.out, identity, np.concatenate(vectors))
    emit(f"{encoder_name}_feature_archive_complete", trials=len(trials), width=width, out=str(args.out))


if __name__ == "__main__":
    main()
