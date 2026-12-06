"""Project frozen EEG recordings on donors and center them on six early trials."""

import json
import numpy as np
from benchmark.protocol import digest as trial_digest
ENCODERS = {"reve": "early_middle_late", "timestral": "timestral_context_early_middle_late",
            "reve_attention": "first_layer_head_mean"}


def load_frozen_sensor(path, trials, encoder):
    expected = trial_digest(trials)
    with np.load(path, allow_pickle=False) as archive:
        source = json.loads(archive["identity"].item())
        matrix = archive["features"]
    if source["trials"] != expected or source["pooling"] != ENCODERS[encoder]:
        raise ValueError(f"{path} belongs to a different encoder or trial table.")
    if matrix.ndim != 2 or len(matrix) != len(trials) or not matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError(f"{path} must contain finite features for every trial.")
    return matrix, source
