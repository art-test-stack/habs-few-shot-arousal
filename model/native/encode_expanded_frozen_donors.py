"""Reproduce the original frozen extractors on verified training-donor windows."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
from time import monotonic, sleep
import numpy as np
import torch
from arousal_baseline import EEG
from finetune_arousal import emit, write_atomic, write_json
from frozen_sensor_arousal import ENCODERS
from pooled_reve_meta_arousal import pool_tokens
from reve_encoder import ReveEncoder
from reve_increment_arousal import MODEL_FILES, POSITION_FILES, snapshot_hashes
from stage_expanded_frozen_donors import read_donor, verified_output
from benchmark.recordings import checksum as file_hash
from timestral_encoder import TimestralEncoder
ENCODER_SETTINGS = {"reve": (32, 1536), "timestral": (16, 1152)}


@torch.inference_mode()
def encode_reve(encoder, values):
    eeg = torch.from_numpy(values)
    positions = encoder._positions.unsqueeze(0).expand(len(eeg), -1, -1)
    tokens = encoder._model(eeg, positions)
    if tokens.shape[:2] != (len(eeg), len(EEG)):
        raise ValueError("The frozen REVE checkpoint returned unexpected token dimensions.")
    return pool_tokens(tokens).cpu().numpy()


@torch.inference_mode()
def encode_timestral(encoder, values):
    # Match the batched extraction used for the four original panels.
    output = []
    model = encoder._forecaster
    hook = model.model.transformer.register_forward_hook(lambda _module, _args, tokens: output.append(tokens))
    try:
        model.forecast(values, prediction_length=encoder.patch_size, symmetric_averaging=False)
    finally:
        hook.remove()
    patches = (encoder.context_samples + encoder.patch_size - 1) // encoder.patch_size
    shape = (len(values) * len(EEG), patches + 1, encoder.embedding_width)
    if len(output) != 1 or output[0].shape != shape:
        raise ValueError("The frozen Timestral checkpoint returned unexpected context tokens.")
    tokens = output[0][:, :patches].reshape(len(values), len(EEG), 3, patches // 3, encoder.embedding_width)
    return tokens.mean(dim=(1, 3)).flatten(start_dim=1).float().cpu().numpy()


def load_reference(args):
    name = args.encoder
    with np.load(args.original, allow_pickle=False) as archive:
        old = json.loads(archive["identity"].item())
    verified = {
        "model": snapshot_hashes(args.models / "reve", MODEL_FILES),
        "positions": snapshot_hashes(args.models / "positions", POSITION_FILES),
        "channels": list(EEG), "pooling": ENCODERS[name], "device": "cpu",
        "batch_size": ENCODER_SETTINGS[name][0],
    }
    if name == "timestral":
        verified["timestral"] = snapshot_hashes(args.models / name, ("config.json", "model.safetensors"))
    if any(old[key] != value for key, value in verified.items()):
        raise ValueError("Use the exact original encoder weights, channel order, and pooling.")
    return verified


def open_encoder(args):
    if args.encoder == "reve":
        model = ReveEncoder(args.models / "reve", args.models / "positions", EEG)
        return model, encode_reve
    return TimestralEncoder(args.models / "timestral", EEG), encode_timestral


def read_encoded(path, receipt, width):
    if file_hash(path) != receipt["sha256"]:
        raise ValueError(f"{path} differs from its stored encoder receipt.")
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
        matrix = archive["features"]
    if (identity != receipt["identity"] or matrix.shape != (identity["rows"], width)
            or matrix.dtype != np.float32 or not np.isfinite(matrix).all()):
        raise ValueError(f"{path} must match its verified encoder identity and trial count.")
    return matrix


def encode_recording(entry, config, args, model, encode):
    who = entry["identity"]["recording"]["participant"]
    source = args.donors / f"{who}.npz"
    target, receipt = args.out / f"{who}.npz", args.out / f"{who}.json"
    chunk, width = ENCODER_SETTINGS[args.encoder]
    identity = {**config, "source_donor_sha256": entry["sha256"], "recording": entry["identity"]["recording"],
                "rows": entry["identity"]["rows"], "trials": entry["identity"]["trials"],
                "normalized_eeg_sha256": entry["identity"]["normalized_eeg_sha256"]}
    if receipt.exists():
        existing = json.loads(receipt.read_text())
        if existing["identity"] != identity:
            raise ValueError(f"The normalized donor source for {who} changed.")
        read_encoded(target, existing, width)
        return existing
    _, windows, _ = read_donor(source, entry)
    matrix = np.empty((len(windows), width), dtype=np.float32)
    for start in range(0, len(windows), chunk):
        end = min(start + chunk, len(windows))
        matrix[start:end] = encode(model, windows[start:end])

    def save(pending):
        with pending.open("wb") as stream:
            np.savez(stream, identity=json.dumps(identity, sort_keys=True), features=matrix)

    write_atomic(target, save)
    entry = {"identity": identity, "sha256": file_hash(target)}
    read_encoded(target, entry, width)
    write_json(receipt, entry)
    return entry


def encode_donors(args):
    source_path = args.donors / "source-manifest.json"
    initial = json.loads(source_path.read_text())
    old = load_reference(args)
    config = {"version": 1, "encoder": args.encoder, "extractor": old,
              "original_encoder_sha256": file_hash(args.original), "source_manifest_sha256": file_hash(source_path)}
    model, encode = open_encoder(args)
    selected = initial["recordings"][:args.limit]
    pending = {record["participant"]: record for record in selected}
    encoded = {}
    while pending:
        until = monotonic() + args.wait_seconds
        ready = [person for person in pending if (args.donors / f"{person}.json").exists()]
        while not ready and monotonic() < until:
            sleep(2)
            ready = [person for person in pending if (args.donors / f"{person}.json").exists()]
        if not ready:
            raise TimeoutError("Waiting for verified donor windows to appear.")
        for person in ready:
            donor = json.loads((args.donors / f"{person}.json").read_text())
            if donor["identity"]["recording"] != pending.pop(person):
                raise ValueError("Every encoded row must come from the expected pinned recording.")
            entry = encode_recording(donor, config, args, model, encode)
            encoded[person] = entry
            emit("expanded_encoder_checkpoint", encoder=args.encoder, verified=len(encoded),
                 scheduled=len(selected), rows=entry["identity"]["rows"])
    if len(encoded) == len(initial["recordings"]):
        entries = [encoded[record["participant"]] for record in initial["recordings"]]
        path = args.out / "manifest.json"
        verified_output(path, {"configuration": config, "recordings": entries})
        emit("expanded_encoder_complete", encoder=args.encoder, recordings=len(entries),
             rows=sum(row["identity"]["rows"] for row in entries), sha256=file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("donors", "models", "original", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--encoder", choices=tuple(ENCODER_SETTINGS), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--wait-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.wait_seconds < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Choose a nonnegative wait and a positive smoke limit.")
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".encode.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        encode_donors(args)


if __name__ == "__main__":
    main()
