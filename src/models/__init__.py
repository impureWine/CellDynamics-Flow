"""Shared feature and persistence contracts for fate models."""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import anndata as ad
import numpy as np
from numpy.typing import NDArray
from scipy import sparse

from ..data_pipeline import FATES


def expression(data: ad.AnnData, genes: Sequence[str]) -> NDArray[np.float32]:
    """Read normalized expression in training feature order.

    Args:
        data: Annotated cohort.
        genes: Unique ordered training features.

    Returns:
        Dense float32 cell-by-feature matrix.
    """
    if not data.var_names.is_unique or len(set(genes)) != len(genes):
        raise ValueError("Gene identifiers must be unique.")
    x = data[:, list(genes)].X
    return np.asarray(x.toarray() if sparse.issparse(x) else x, dtype=np.float32)


def targets(data: ad.AnnData) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Encode DPT and lineage labels in canonical probability-column order.

    Args:
        data: Labeled training cohort.

    Returns:
        Time and integer fate targets.
    """
    time = data.obs["dpt_pseudotime"].to_numpy(dtype=np.float32, copy=True)
    if not np.all((time >= 0) & (time <= 1)):
        raise ValueError("Expected finite normalized DPT.")
    fate = np.array([FATES.index(s) for s in data.obs["lineage_fate"]], dtype=np.int64)
    return time, fate


@contextmanager
def atomic_output(path: Path) -> Iterator[Path]:
    """Stage a single output beside its destination.

    Args:
        path: Destination file.

    Yields:
        Temporary path replaced atomically on success.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        staged = Path(handle.name)
    try:
        yield staged
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
