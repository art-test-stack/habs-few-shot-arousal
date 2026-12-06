"""Compare posterior offsets under point, endpoint-censored, and heavy-tailed likelihoods."""

import numpy as np
from scipy.special import log_ndtr, softmax
from scipy.stats import norm, t
GRID = np.linspace(-6., 6., 601)
STUDENT_DF = 4.
IQR_MATCH = norm.ppf(.75) / t.ppf(.75, STUDENT_DF)


def posterior_median(log_density):
    probability = softmax(log_density)
    middle_cdf = np.cumsum(probability) - .5 * probability
    return float(np.interp(.5, middle_cdf, GRID))


def offsets(ratings, center, variance):
    if not len(ratings):
        return 0., 0., 0.
    scale = np.sqrt(variance["within"])
    prior = -.5 * GRID ** 2 / variance["between"]
    standard = (ratings[:, None] - center[:, None] - GRID[None]) / scale
    interior = -.5 * standard ** 2
    point = posterior_median(prior + interior.sum(axis=0))
    low, high = ratings == 1., ratings == 9.
    gaussian = interior.copy()
    gaussian[low], gaussian[high] = log_ndtr(standard[low]), log_ndtr(-standard[high])
    gaussian = posterior_median(prior + gaussian.sum(axis=0))
    heavy = standard / IQR_MATCH
    student = -(.5 * (STUDENT_DF + 1.)) * np.log1p(heavy ** 2 / STUDENT_DF)
    student[low] = t.logcdf(heavy[low], STUDENT_DF)
    student[high] = t.logsf(heavy[high], STUDENT_DF)
    return point, gaussian, posterior_median(prior + student.sum(axis=0))
