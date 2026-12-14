"""Read and analyze a user-provided AnnData cohort."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from app.server import DATA, Payload, describe, network
from src.config_schema import load_config
from src.data_pipeline import FATES, TYPES
from src.models.deep_dynamics import DeepFateNet
from src.trajectory_analysis import (
    compute_dpt_pseudotime, compute_velocity_streamlines, run_manifold_and_paga,
)

MAX_UPLOAD_MB = 64
MAX_MATRIX_ENTRIES = 30_000_000


@dataclass
class UploadedCohort:
    """Analysis and model availability for one browser session."""

    adata: ad.AnnData
    overview: Payload
    model: DeepFateNet | None
    model_note: str


def inspect_hdf5(group: h5py.Group, budget: list[int], depth: int = 0) -> None:
    """Reject linked storage and cap expanded HDF5 array sizes before loading."""
    if depth > 20:
        raise ValueError("H5AD groups are nested too deeply.")
    for name in group:
        if not isinstance(group.get(name, getlink=True), h5py.HardLink):
            raise ValueError("H5AD must be self-contained.")
        item = group[name]
        if isinstance(item, h5py.Group):
            inspect_hdf5(item, budget, depth + 1)
        else:
            if item.is_virtual or item.external:
                raise ValueError("H5AD must be self-contained.")
            budget[0] -= max(1, item.size) * max(1, item.dtype.itemsize)
            if budget[0] < 0:
                raise ValueError("Expanded H5AD arrays exceed the upload processing limit.")


def process_upload(contents: bytes) -> UploadedCohort:
    """Validate counts, compute trajectory results and run compatible inference.

    Args:
        contents: Bytes of a self-contained .h5ad file.

    Returns:
        Session-scoped annotated data and dashboard payload.
    """
    if not contents or len(contents) > MAX_UPLOAD_MB * 1024**2:
        raise ValueError(f"Choose an H5AD file up to {MAX_UPLOAD_MB} MB.")
    try:
        with h5py.File(BytesIO(contents), "r") as handle:
            inspect_hdf5(handle, [256 * 1024**2])
        with TemporaryDirectory(prefix="cellflow-") as folder:
            path = Path(folder) / "upload.h5ad"
            path.write_bytes(contents)
            original = ad.read_h5ad(path)
    except (OSError, KeyError, TypeError) as exc:
        raise ValueError("The file could not be read as a valid .h5ad.") from exc

    if not 12 <= original.n_obs <= 8000 or original.n_vars < 2:
        raise ValueError("Expected 12–8,000 cells and at least two genes.")
    if not original.var_names.is_unique or not original.obs_names.is_unique:
        raise ValueError("Cell IDs and gene names must be unique.")
    if "cell_type" not in original.obs or original.obs.cell_type.isna().any():
        raise ValueError("Provide a nonempty obs['cell_type'] label for each cell.")
    types = original.obs.cell_type.astype(str)
    if (types.str.strip() == "").any() or not 2 <= types.nunique() <= 64:
        raise ValueError("Provide 2–64 nonempty cell-type groups.")
    raw = original.layers.get("counts", original.X)
    if raw is None:
        raise ValueError("Provide raw counts in layers['counts'] or X.")
    values = raw.data if sparse.issparse(raw) else np.asarray(raw)
    if not np.issubdtype(values.dtype, np.number) or np.iscomplexobj(values):
        raise ValueError("The count matrix must contain real numbers.")
    if values.size > MAX_MATRIX_ENTRIES:
        raise ValueError("The count matrix exceeds 30 million stored entries.")
    if not np.all(np.isfinite(values) & (values >= 0) & (values == np.floor(values))):
        raise ValueError("Use nonnegative integer counts in layers['counts'] or X.")
    if np.any(np.asarray(raw.sum(axis=1)).ravel() <= 0):
        raise ValueError("Remove cells with zero total counts before uploading.")
    mapping = {name: FATES[i // 2] for i, name in enumerate(TYPES)}
    inferred = types.map(mapping)
    fate = original.obs.get("lineage_fate", inferred).astype(object)
    fate = fate.where(fate.notna(), inferred)
    if (fate.notna() & ~fate.isin(FATES)).any():
        raise ValueError("Use one of the dashboard's four standard lineage_fate labels.")
    obs = pd.DataFrame({"cell_type": types, "lineage_fate": fate}, index=original.obs_names)
    a = ad.AnnData(X=raw, obs=obs, var=pd.DataFrame(index=original.var_names))
    root = original.uns.get("iroot")
    if not (types == "HSC").any():
        if not isinstance(root, (int, np.integer)) or isinstance(root, (bool, np.bool_)) or not 0 <= root < a.n_obs:
            raise ValueError("Provide HSC cells and CD34, or set uns['iroot'] to a valid zero-based cell index.")
        a.uns["iroot"] = int(root)
    elif "CD34" not in a.var_names.str.upper():
        raise ValueError("Provide a CD34 feature to root the trajectory in the HSC group.")

    cfg = load_config()
    model = None
    note = "The trained model is unavailable. DPT-based analysis is ready."
    with threadpool_limits(limits=2):
        run_manifold_and_paga(a, cfg)
        compute_dpt_pseudotime(a)
        compute_velocity_streamlines(a, cfg.grid_res)
        if (DATA / "models/deep_dynamics.pt").is_file():
            candidate = network()
            missing = len(set(candidate.genes) - set(a.var_names))
            if missing:
                note = f"The trained model requires {missing} genes absent from this file. DPT-based analysis is ready."
            else:
                candidate.annotate(a)
                model = candidate
                note = "Model predictions use the bundled checkpoint trained on synthetic cells."
                if not (a.obs.lineage_fate == FATES[0]).any():
                    note += " Perturbation summaries require a stem/progenitor group."
        result = describe(a, model)
    return UploadedCohort(a, result, model, note)
