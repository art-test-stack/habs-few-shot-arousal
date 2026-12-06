"""Compare ridge with a linear or boosted median head on the matched HABS fusion benchmark."""

import numpy as np
BOOSTING_STEPS = 100
BOOSTING_RATE = .05
MIN_LEAF_SAMPLES = 40
BOOSTING_L2 = 1.
ORDINAL_THRESHOLDS = np.arange(1.5, 9., .5)


def ordinal_median(cumulative):
    ordered = np.sort(cumulative, axis=1)
    ratings = np.r_[1., ORDINAL_THRESHOLDS, 9.]
    return np.asarray([np.interp(.5, np.r_[0., row, 1.], ratings) for row in ordered])
