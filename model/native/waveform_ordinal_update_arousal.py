"""Use a six-rating waveform correction to shift ordinal arousal log-odds."""

import numpy as np
from scipy.special import logit
from median_fusion_arousal import ORDINAL_THRESHOLDS
RATINGS = np.r_[1., ORDINAL_THRESHOLDS, 9.]
CUMULATIVE_SMOOTHING = 1e-4
LOG_ODDS_PER_POINT = 1.


def odds_median(cumulative, reference, correction):
    """Anchor the median to the calibrated forecast and shift cumulative log-odds."""
    n = len(reference)
    ordered = np.column_stack([np.zeros(n), np.sort(cumulative, axis=1), np.ones(n)])
    ramp = np.linspace(.01, .99, len(RATINGS))
    smooth = (1 - CUMULATIVE_SMOOTHING) * ordered + CUMULATIVE_SMOOTHING * ramp
    logits = logit(smooth)
    results = []
    for row, rating, delta in zip(logits, reference, correction, strict=True):
        if delta == 0:
            results.append(rating)
        else:
            anchor = np.interp(rating, RATINGS, row)
            results.append(np.interp(anchor + LOG_ODDS_PER_POINT * delta, row, RATINGS))
    return np.asarray(results)
