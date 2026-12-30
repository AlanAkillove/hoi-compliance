"""Group-aware fold construction for cross-fitting probes and fusion models."""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Mapping, Sequence

from ..datasets.construction import find_near_duplicate_groups


def load_duplicate_pairs(path: str | Path | None) -> list[dict]:
    """Load near-duplicate pairs; an explicitly provided missing file is an error.

    Returning an empty list silently would change the cross-fitting protocol to
    ordinary image-level folds, so callers must generate the list with
    ``scripts/prepare/build_duplicate_pairs.py`` before real experiments.
    """
    if path is None:
        return []
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"duplicate pair file not found: {p}. Generate it with "
            "scripts/prepare/build_duplicate_pairs.py"
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        pairs = data.get("strong_pairs")
        if pairs is None:
            raise ValueError("duplicate JSON must contain a 'strong_pairs' list")
        data = pairs
    if not isinstance(data, list):
        raise ValueError("duplicate JSON must be a list or an object with 'strong_pairs'")
    for pair in data:
        fields = [pair.get("a"), pair.get("b")] if isinstance(pair, dict) else pair
        if not (isinstance(fields, list) and len(fields) == 2 and
                all(isinstance(x, str) and x.strip() for x in fields)):
            raise ValueError("Expected a pair of image paths or an object with a and b")
    return list(data)


def build_group_folds(
    image_names: Sequence[str],
    duplicate_pairs: Sequence[dict | tuple[str, str]] = (),
    n_folds: int = 5,
    seed: int = 0,
) -> dict[str, int]:
    """Assign near-duplicate/source groups to folds without splitting a group.

    Larger groups are placed first into the currently smallest fold. The mapping
    is deterministic for a fixed input order and seed.
    """
    names = sorted(set(image_names))
    if n_folds < 2:
        return {n: 0 for n in names}
    gid = find_near_duplicate_groups(names, duplicate_pairs)
    by_group: dict[int, list[str]] = collections.defaultdict(list)
    for n in names:
        by_group[gid[n]].append(n)
    groups = sorted(by_group.values(), key=lambda g: (-len(g), g[0]))
    fold_sizes = [0] * n_folds
    fold_of: dict[str, int] = {}
    import numpy as np

    rng = np.random.default_rng(seed)
    tie_order = rng.permutation(n_folds).tolist()
    for g in groups:
        min_size = min(fold_sizes)
        candidates = [k for k in tie_order if fold_sizes[k] == min_size]
        k = candidates[0] if candidates else int(np.argmin(fold_sizes))
        for n in g:
            fold_of[n] = k
        fold_sizes[k] += len(g)
    return fold_of


def validate_group_isolation(fold_of: Mapping[str, int], duplicate_pairs: Sequence[dict | tuple[str, str]]) -> bool:
    for p in duplicate_pairs:
        if isinstance(p, dict):
            a, b = Path(str(p.get("a", ""))).name, Path(str(p.get("b", ""))).name
        else:
            a, b = Path(p[0]).name, Path(p[1]).name
        if a in fold_of and b in fold_of and fold_of[a] != fold_of[b]:
            return False
    return True
