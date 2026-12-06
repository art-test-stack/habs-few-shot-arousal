"""Verify and stream additional official HABS recordings into REVE feature checkpoints."""

from hashlib import sha1
import re
from benchmark.recordings import REVISION, checksum as file_hash
LABELS = "labels_train.csv"
RECORDING = re.compile(r"PREPROCESSED/(P\d+)/\1_day-1_task-emotion-video_multimodal\.bdf")


def verify_labels(path, canonical):
    data = path.read_bytes()
    blob = sha1(f"blob {len(data)}\0".encode() + data, usedforsecurity=False).hexdigest()
    if len(data) != canonical.size or blob != canonical.blob_id:
        raise ValueError("The bucket labels must match the pinned official HABS labels.")
    return file_hash(path)
