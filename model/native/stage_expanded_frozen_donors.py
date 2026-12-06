"""Stage verified EEG and peripheral features for training-only HABS donors."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.utils import disable_progress_bars
import numpy as np
import pandas as pd
from arousal_baseline import EEG, load_labels
from extract_donor_reve import LABELS, RECORDING, REVISION, verify_labels
from finetune_arousal import emit, write_atomic, write_json
from finetune_reve_arousal import load_eeg_trials
from frozen_sensor_arousal import trial_digest
from benchmark.recordings import DATASET, checksum as file_hash
from verify_frozen_encoder_inputs import TrialNormalizer

DONOR_PANEL = "training_donors"
EXPECTED_DONORS = 152
PREVIOUS_REFERENCE_COUNT = 99
MIN_FREE = 1024 ** 3
HTTPS_BLOCK = 4 * 1024 ** 2
NORMALIZED_SAMPLES = 1900
ROW_COLUMNS = ("participant", "clip", "arousal", "onset")
FEATURE_COLUMNS = ("eeg", "peripheral", "eda_dynamics")
LABEL_SHA256 = "c981a6836dfcd6af2b4c68ca3fab0283453f934522217b7b5c66e03119430fcd"


def source_manifest(api, labels, reference, source_bucket):
    fixed = json.loads(reference.read_text())
    if ((fixed["canonical_repo"], fixed["revision"]) != (DATASET, REVISION)
            or fixed["bucket"] not in (None, source_bucket)
            or fixed["labels_sha256"] != LABEL_SHA256 or file_hash(labels) != LABEL_SHA256):
        raise ValueError("The expansion must use the official Day 1 mirror and the known original cohort.")
    original = {RECORDING.fullmatch(row["path"])[1] for row in fixed["matched"]}
    if len(original) != PREVIOUS_REFERENCE_COUNT:
        raise ValueError("The original cohort must have all 99 unique participant recordings.")
    day_one = set(load_labels(labels).query("day == 1")["participant_id"])
    bucket = {}
    for row in api.list_bucket_tree(source_bucket, prefix="PREPROCESSED", recursive=True):
        match = RECORDING.fullmatch(row.path)
        if match and match[1] in day_one and match[1] not in original:
            bucket[row.path] = row
    if len(bucket) != EXPECTED_DONORS:
        raise ValueError(f"Expected {EXPECTED_DONORS} eligible additional recordings, found {len(bucket)}.")
    official = {row.path: row for row in api.get_paths_info(DATASET, [LABELS, *sorted(bucket)], repo_type="dataset",
                                                           revision=REVISION)}
    if verify_labels(labels, official[LABELS]) != LABEL_SHA256:
        raise ValueError("The labels must match the pinned official HABS data.")
    records = []
    for name in sorted(bucket):
        canonical, mirrored = official[name], bucket[name]
        if (not canonical.lfs or not canonical.xet_hash
                or (canonical.xet_hash, canonical.size) != (mirrored.xet_hash, mirrored.size)):
            raise ValueError(f"{name} must match its pinned official recording.")
        records.append({"path": name, "participant": RECORDING.fullmatch(name)[1], "bytes": mirrored.size,
                        "sha256": canonical.lfs.sha256, "xet_hash": canonical.xet_hash})
    config = {"dataset": DATASET, "bucket": source_bucket, "revision": REVISION, "labels_sha256": LABEL_SHA256,
              "original_recording_audit_sha256": file_hash(reference), "channels": list(EEG),
              "normalized_samples": NORMALIZED_SAMPLES, "version": 1}
    return {"configuration": config, "recordings": records}, bucket


def read_donor(path, entry):
    if file_hash(path) != entry["sha256"]:
        raise ValueError(f"{path} differs from its donor receipt.")
    with np.load(path, allow_pickle=False) as archive:
        identity = json.loads(archive["identity"].item())
        if identity != entry["identity"]:
            raise ValueError(f"{path} belongs to another donor or source revision.")
        trials = pd.DataFrame({name: archive[name] for name in ROW_COLUMNS}).assign(panel=DONOR_PANEL)
        signals = archive["normalized_eeg"]
        features = [archive[name] for name in FEATURE_COLUMNS]
    if (signals.shape != (len(trials), len(EEG), NORMALIZED_SAMPLES) or signals.dtype != np.float32
            or not np.isfinite(signals).all() or identity["trials"] != trial_digest(trials)
            or identity["normalized_eeg_sha256"] != sha256(np.ascontiguousarray(signals)).hexdigest()
            or not trials["participant"].eq(identity["recording"]["participant"]).all()
            or not trials["arousal"].between(1., 9.).all() or not np.isfinite(trials["onset"]).all()
            or any(value.ndim != 2 or len(value) != len(trials) or not np.isfinite(value).all() for value in features)):
        raise ValueError(f"{path} contains misaligned trials or nonfinite features.")
    return trials, signals, features


def raw_path(out, record):
    return out / ".staging" / record["participant"] / record["path"]


def matches_raw(path, record):
    return path.is_file() and path.stat().st_size == record["bytes"] and file_hash(path) == record["sha256"]


def download_batch(batch, out, api, bucket, source_bucket):
    missing = []
    for record in batch:
        if (out / f"{record['participant']}.json").exists():
            continue
        path = raw_path(out, record)
        if matches_raw(path, record):
            continue
        pending = path.with_suffix(".bdf.incomplete")
        pending.parent.mkdir(parents=True, exist_ok=True)
        if matches_raw(pending, record):
            pending.replace(path)
            continue
        pending.unlink(missing_ok=True)
        path.unlink(missing_ok=True)
        missing.append((record, path, pending))
    if not missing:
        return
    api.download_bucket_files(source_bucket, [(bucket[row["path"]], pending) for row, _, pending in missing],
                              raise_on_missing_files=True)
    for record, path, pending in missing:
        if not matches_raw(pending, record):
            raise ValueError(f"{record['path']} failed the pinned recording SHA-256 check.")
        pending.replace(path)


def download_ranges(record, out, filesystem, source_bucket):
    if (out / f"{record['participant']}.json").exists():
        return
    path = raw_path(out, record)
    if matches_raw(path, record):
        return
    xet = path.with_suffix(".bdf.incomplete")
    if matches_raw(xet, record):
        xet.replace(path)
        return
    partial = path.with_suffix(".bdf.https-incomplete")
    path.parent.mkdir(parents=True, exist_ok=True)
    written = partial.stat().st_size if partial.exists() else 0
    if written > record["bytes"]:
        partial.unlink()
        written = 0
    address = f"hf://buckets/{source_bucket}/{record['path']}"
    if written < record["bytes"]:
        with filesystem.open(address, "rb", block_size=HTTPS_BLOCK, cache_type="none") as source, partial.open("ab") as output:
            source.seek(written)
            for start in range(written, record["bytes"], HTTPS_BLOCK):
                length = min(HTTPS_BLOCK, record["bytes"] - start)
                chunk = source.read(length)
                if len(chunk) != length:
                    raise OSError("The mirror returned an incomplete byte range.")
                output.write(chunk)
    if not matches_raw(partial, record):
        partial.unlink(missing_ok=True)
        raise ValueError(f"{record['path']} failed the pinned recording SHA-256 check.")
    partial.replace(path)
    xet.unlink(missing_ok=True)


def stage_recording(record, config, labels, out):
    person = record["participant"]
    path, receipt = out / f"{person}.npz", out / f"{person}.json"
    root = out / ".staging" / person
    raw = raw_path(out, record)
    source = {**config, "recording": record}
    if receipt.exists():
        entry = json.loads(receipt.read_text())
        if any(entry["identity"][key] != value for key, value in source.items()):
            raise ValueError(f"The source identity for {person} changed.")
        read_donor(path, entry)
        raw.unlink(missing_ok=True)
        return entry
    root.mkdir(exist_ok=True)
    if not (root / LABELS).is_file():
        (root / LABELS).symlink_to(labels.resolve())
    try:
        rows = load_eeg_trials(root, TrialNormalizer(), allow_empty=True).assign(panel=DONOR_PANEL)
    finally:
        raw.unlink()
    values = {name: rows[name].to_numpy(dtype=str if name in ("participant", "clip") else float)
              for name in ROW_COLUMNS}
    typed = {name: np.stack(rows[name]) if len(rows) else np.empty((0, 0), dtype=float) for name in FEATURE_COLUMNS}
    eeg = (np.stack(rows["normalized_eeg"]) if len(rows)
           else np.empty((0, len(EEG), NORMALIZED_SAMPLES), dtype=np.float32))
    # Normalize archived string dtypes before computing the fingerprint.
    trial_rows = pd.DataFrame(values).assign(panel=DONOR_PANEL)
    identity = {**source, "rows": len(rows), "trials": trial_digest(trial_rows),
                "normalized_eeg_sha256": sha256(np.ascontiguousarray(eeg)).hexdigest()}

    def save(pending):
        with pending.open("wb") as stream:
            np.savez_compressed(stream, identity=json.dumps(identity, sort_keys=True),
                                normalized_eeg=eeg, **values, **typed)

    write_atomic(path, save)
    entry = {"identity": identity, "sha256": file_hash(path)}
    read_donor(path, entry)
    write_json(receipt, entry)
    return entry


def verified_output(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"{path} must reproduce the verified manifest.")
    else:
        write_json(path, data)


def stage_order(record, out):
    complete = (out / f"{record['participant']}.json").exists()
    raw = raw_path(out, record)
    pending = raw.with_suffix(".bdf.incomplete")
    downloaded = not complete and (matches_raw(raw, record) or matches_raw(pending, record))
    return not complete, not downloaded, pending.exists(), record["bytes"], record["path"]


def stage(args):
    disable_progress_bars()
    source_bucket = os.environ["HABS_SOURCE_BUCKET"]
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    filesystem = HfFileSystem(token=token) if args.transport == "https-range" else None
    source, bucket = source_manifest(api, args.labels, args.reference, source_bucket)
    config, all_records = source["configuration"], source["recordings"]
    verified_output(args.out / "source-manifest.json", source)
    selected = all_records[:args.limit]
    if args.limit is None:
        selected = sorted(selected, key=lambda record: stage_order(record, args.out))
    emit("expanded_donor_source_verified", recordings=len(all_records), scheduled=len(selected),
         source_sha256=file_hash(args.out / "source-manifest.json"))
    entries = []

    def checkpoint(record):
        if filesystem is not None:
            download_ranges(record, args.out, filesystem, source_bucket)
        return stage_recording(record, config, args.labels, args.out)

    def record_completed(entry):
        entries.append(entry)
        emit("expanded_donor_checkpoint", verified=len(entries), scheduled=len(selected), rows=entry["identity"]["rows"])

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        if filesystem is not None:
            in_flight = sorted((row["bytes"] for row in selected if not (args.out / f"{row['participant']}.json").exists()),
                               reverse=True)[:args.workers]
            if shutil.disk_usage(args.out).free < sum(in_flight) + MIN_FREE:
                raise OSError("The staging area needs one GiB free after downloading the active recordings.")
            pending = [executor.submit(checkpoint, record) for record in selected]
            try:
                for future in as_completed(pending):
                    record_completed(future.result())
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
        else:
            for start in range(0, len(selected), args.workers):
                batch = selected[start:start+args.workers]
                remaining = sum(row["bytes"] for row in batch if not (args.out / f"{row['participant']}.json").exists())
                if shutil.disk_usage(args.out).free < remaining + MIN_FREE:
                    raise OSError("The staging area needs one GiB free after downloading the next donor batch.")
                download_batch(batch, args.out, api, bucket, source_bucket)
                for entry in executor.map(checkpoint, batch):
                    record_completed(entry)
    if len(entries) == EXPECTED_DONORS:
        path = args.out / "manifest.json"
        ordered = sorted(entries, key=lambda entry: entry["identity"]["recording"]["path"])
        verified_output(path, {"configuration": config, "recordings": ordered})
        emit("expanded_donor_stage_complete", recordings=len(entries), rows=sum(row["identity"]["rows"] for row in entries),
             sha256=file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("labels", "reference", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--transport", choices=("xet", "https-range"), default="xet")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and not 1 <= args.limit <= EXPECTED_DONORS):
        parser.error("Choose positive worker and recording counts within the cohort.")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / ".staging").mkdir(exist_ok=True)
    with (args.out / ".stage.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        stage(args)


if __name__ == "__main__":
    main()
