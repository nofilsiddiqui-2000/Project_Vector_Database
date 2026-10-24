"""Synthetic filter attributes.

Step 1 only needs the simplest case: a random (uncorrelated) filter that matches
an exact fraction of the database. Correlated filters come later.
"""

import numpy as np


def random_filter_mask(n, selectivity, seed=0):
    """Boolean mask over n vectors with exactly round(n * selectivity) True entries."""
    count = max(1, round(n * selectivity))
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    mask[rng.choice(n, size=count, replace=False)] = True
    return mask
