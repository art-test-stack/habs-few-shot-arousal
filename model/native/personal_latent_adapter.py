"""Fit four-coefficient personal adapters of a frozen REVE–Timestral readout."""

import numpy as np
from canonical_encoder_fusion import CONSENSUS, DIFFERENCE
from frozen_encoder_fusion import WIDTH
from verify_frozen_encoder_inputs import ENCODERS


def frozen_features(features, fit, held, groups, fusion, canonical):
    aligned = []
    for i, name in enumerate(ENCODERS):
        state = fusion["representations"][name]
        center, directions, scale = (np.asarray(state[key]) for key in ("center", "directions", "scale"))
        raw = features[name]
        donor = raw[fit.index].astype(float)
        for loc in groups:
            donor[loc] -= donor[loc].mean(axis=0)
        x = (donor @ directions.T) / scale
        z = ((raw[held.index] - center) @ directions.T) / scale
        rotation = np.asarray(canonical["rotations"][i])
        spread = np.asarray(canonical["view_scales"][i])
        aligned.append(((x @ rotation) / spread, (z @ rotation) / spread))
    consensus = np.asarray(canonical["scales"][CONSENSUS])
    difference = np.asarray(canonical["scales"][DIFFERENCE])
    half = WIDTH // 2
    return tuple(np.column_stack((((a + b) / 2. / consensus)[:, :half], ((a - b) / 2. / difference)[:, :half]))
                 for a, b in zip(*aligned, strict=True))
