"""Bootstrap helpers."""
from __future__ import annotations

import numpy as np


def image_cluster_bootstrap_indices(n_images: int, n_boot: int = 2000, seed: int = 7) -> np.ndarray:
    """Draw image-level bootstrap index matrices shared by paired comparisons."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n_images, size=(n_boot, n_images))
