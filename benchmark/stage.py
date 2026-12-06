"""Download the 99 official benchmark BDFs from the approved mirror."""

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi
import numpy as np

from .protocol import BENCHMARK
from .recordings import FILE, checksum, load_labels

SELECTION = ((42, 16), (741, 16), (1717, 32), (3141, 32), (8153, 32), (8731, 40), (5219, 64))


def select_panels(people):
    remaining = sorted(people)
    if len(remaining) != 251:
        raise ValueError(f"Expected 251 eligible mirror recordings, found {len(remaining)}.")
    selected = {}
    for seed, count in SELECTION:
        group = set(np.random.default_rng(seed).choice(remaining, count, replace=False))
        selected[seed] = group
        remaining = sorted(set(remaining) - group)
    initial = sorted(selected[5219])
    excluded = set(np.random.default_rng(12092).choice(initial, 16, replace=False))
    pool = sorted(set(initial) - excluded)
    replay = set(np.random.default_rng(9208).choice(pool, 32, replace=False))
    return {"earlier_calibration": selected[1717], "replay": replay,
            "replay_remainder": set(pool) - replay, "unallocated": set(remaining)}


def stage(destination):
    bucket = os.environ["HABS_SOURCE_BUCKET"]
    api = HfApi(token=os.environ["HF_TOKEN"])
    destination.mkdir(parents=True, exist_ok=True)
    labels = destination / "labels_train.csv"
    if not labels.is_file():
        api.download_bucket_files(bucket, [("labels_train.csv", labels)], raise_on_missing_files=True)
    if checksum(labels) != BENCHMARK["labels_sha256"]:
        raise ValueError("The mirror's ratings differ from the pinned release.")
    rated = load_labels(labels).groups
    entries = {}
    for entry in api.list_bucket_tree(bucket, prefix="PREPROCESSED", recursive=True):
        path = Path(entry.path)
        match = FILE.fullmatch(path.name)
        if match and match[1] == path.parent.name and match[1] in rated:
            entries[match[1]] = entry
    completed = 0
    for panel, people in select_panels(entries).items():
        panel_dir = destination / panel
        panel_dir.mkdir(parents=True, exist_ok=True)
        panel_labels = panel_dir / labels.name
        if not panel_labels.exists() and not panel_labels.is_symlink():
            panel_labels.symlink_to(Path("..") / labels.name)
        if not panel_labels.is_file() or checksum(panel_labels) != BENCHMARK["labels_sha256"]:
            raise ValueError(f"{panel_labels} differs from the pinned labels.")
        wanted = set(BENCHMARK["recording_sha256"][panel])
        for person in sorted(people):
            entry = entries[person]
            path = panel_dir / entry.path
            path.parent.mkdir(parents=True, exist_ok=True)
            fingerprint = checksum(path) if path.is_file() else None
            if fingerprint not in wanted:
                pending = path.with_suffix(".bdf.incomplete")
                api.download_bucket_files(bucket, [(entry, pending)], raise_on_missing_files=True)
                fingerprint = checksum(pending)
                if fingerprint not in wanted:
                    raise ValueError("A mirror recording differs from the pinned release.")
                pending.replace(path)
            wanted.remove(fingerprint)
            completed += 1
            print(f"verified {completed}/99", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    stage(parser.parse_args().out)
