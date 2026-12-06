"""Fit donor-weighted PLS directions on chronological arousal contrasts."""

import numpy as np


def pls_directions(design, target, weights, width):
    """Fit PLS1 without an intercept to donor-weighted query contrasts."""
    roots = np.sqrt(weights / weights.sum())
    x = design * roots[:, None]
    y = target * roots
    axes, loadings = [], []
    for _ in range(width):
        direction = x.T @ y
        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            raise ValueError("The donor contrasts do not span enough supervised directions.")
        direction /= norm
        score = x @ direction
        norm_squared = score @ score
        loading = (score @ x) / norm_squared
        x -= np.outer(score, loading)
        y -= score * ((score @ y) / norm_squared)
        axes.append(direction)
        loadings.append(loading)
    weights_matrix = np.column_stack(axes)
    inner = np.asarray(loadings) @ weights_matrix
    return np.linalg.solve(inner.T, weights_matrix.T).T
