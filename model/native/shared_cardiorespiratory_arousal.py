"""Fit the same shared ordinal head with aligned physiology, shuffled timing, and no added features."""

import numpy as np
from median_fusion_arousal import ORDINAL_THRESHOLDS
SHARED_LEAVES = 31


def threshold_inputs(features):
    count = len(ORDINAL_THRESHOLDS)
    return np.column_stack((np.repeat(features, count, axis=0), np.tile(ORDINAL_THRESHOLDS, len(features))))
