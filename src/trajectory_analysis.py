"""Infer hematopoietic trajectories and interpolate developmental flow in UMAP."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import anndata as ad
import numpy as np
import scanpy as sc
from scipy import sparse
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .config_schema import ROOT, Config, load_config
from .data_pipeline import MARKERS


def run_manifold_and_paga(adata: ad.AnnData, cfg: Config) -> ad.AnnData:
    """Normalize raw counts and infer the embedding and cell-type topology.

    Args:
        adata: Cohort with raw counts and cell-type annotations.
        cfg: Validated feature selection, seed and neighbor settings.

    Returns:
        Annotated cohort. The PCA feature mask preserves the full count layer.
    """
    if "counts" not in adata.layers:
        adata.layers["counts"] = adata.X.copy()
    adata.X = adata.layers["counts"].astype(np.float32, copy=True)
    adata.uns.pop("log1p", None)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(cfg.n_top_genes, adata.n_vars))
    markers = {name for group in MARKERS for name in group}
    selected = adata.var["highly_variable"] | adata.var_names.str.upper().isin(markers)
    adata.var["highly_variable"] = selected
    dims = min(30, int(selected.sum()) - 1, adata.n_obs - 1)
    if dims < 1 or adata.n_obs < 12:
        raise ValueError("Trajectory inference requires 12 cells and two selected genes.")
    sc.pp.pca(adata, n_comps=dims, svd_solver="arpack", random_state=cfg.seed)
    sc.pp.neighbors(adata, n_neighbors=min(cfg.n_neighbors, adata.n_obs - 1),
                    use_rep="X_pca", random_state=cfg.seed)
    sc.tl.diffmap(adata, n_comps=10, random_state=cfg.seed)
    sc.tl.umap(adata, random_state=cfg.seed)
    sc.tl.leiden(adata, flavor="igraph", directed=False, n_iterations=2, random_state=cfg.seed)
    groups = adata.obs["cell_type"].astype("category").cat.remove_unused_categories()
    adata.obs["cell_type"] = groups
    sc.tl.paga(adata, groups="cell_type")
    labels = groups.cat.categories
    coords = adata.obsm["X_umap"]
    adata.uns["paga_graph"] = {
        "cell_types": labels.tolist(),
        "centroids": np.stack([coords[groups == label].mean(axis=0) for label in labels]),
        "connectivities": adata.uns["paga"]["connectivities"].toarray(),
    }
    return adata


def compute_dpt_pseudotime(adata: ad.AnnData) -> ad.AnnData:
    """Root diffusion time at the highest-CD34 HSC.

    Args:
        adata: Cohort with normalized expression and diffusion components.

    Returns:
        Cohort with scaled DPT. Unreachable cells are flagged and assigned 1.
        For a cohort without HSCs, a pre-existing curated root is required.
    """
    hsc = np.flatnonzero(adata.obs["cell_type"] == "HSC")
    if hsc.size:
        genes = np.flatnonzero(adata.var_names.str.upper() == "CD34")
        if genes.size != 1:
            raise ValueError("Expected a unique CD34 feature for HSC root selection.")
        values = adata[hsc, genes].X
        values = values.toarray() if sparse.issparse(values) else np.asarray(values)
        adata.uns["iroot"] = int(hsc[values.argmax()])
    elif not 0 <= adata.uns.get("iroot", -1) < adata.n_obs:
        raise ValueError("Cohort has neither HSCs nor a valid curated root.")
    sc.tl.dpt(adata)
    times = adata.obs["dpt_pseudotime"].to_numpy(copy=True)
    valid = np.isfinite(times)
    if not valid.any():
        raise ValueError("DPT produced no finite distances from the root.")
    finite = times[valid]
    times[valid] = (finite - finite.min()) / max(np.ptp(finite), 1e-12)
    times[~valid] = 1
    adata.obs["dpt_reachable"] = valid
    adata.obs["dpt_pseudotime"] = times
    return adata


def compute_velocity_streamlines(
    adata: ad.AnnData, grid_res: int = 25, gamma: float = 8.0
) -> ad.AnnData:
    """Estimate pseudotime-directed unit displacements and a masked grid field.

    Args:
        adata: Embedded cells with connectivities and normalized DPT.
        grid_res: Number of grid points on each axis.
        gamma: Forward-time bias in the transition softmax.

    Returns:
        Cohort with sparse transitions, smoothed cell velocities and grid field.
    """
    if grid_res < 2 or not np.isfinite(gamma) or gamma < 0:
        raise ValueError("Expected grid_res >= 2 and finite nonnegative gamma.")
    coords = np.asarray(adata.obsm["X_umap"], dtype=float)
    times = adata.obs["dpt_pseudotime"].to_numpy()
    row, col = adata.obsp["connectivities"].nonzero()
    row, col = row[row != col], col[row != col]
    delta = times[col] - times[row]
    maxima = np.full(adata.n_obs, -np.inf)
    np.maximum.at(maxima, row, delta)
    weights = np.exp(gamma * (delta - maxima[row]))
    weights /= np.bincount(row, weights, minlength=adata.n_obs)[row]
    adata.obsp["transition_probs"] = sparse.csr_matrix(
        (weights, (row, col)), shape=(adata.n_obs, adata.n_obs)
    )
    offsets = coords[col] - coords[row]
    lengths = np.linalg.norm(offsets, axis=1)
    raw = np.zeros_like(coords)
    np.add.at(raw, row, offsets * (weights / (lengths + 1e-6))[:, None])
    tree = cKDTree(coords)
    k = min(20, len(coords))
    dist, idx = tree.query(coords, k=k)
    bandwidth = np.maximum(dist[:, -1:] / 2, 1e-6)
    kernel = np.exp(-0.5 * (dist / bandwidth) ** 2)
    velocity = np.einsum("ij,ijk->ik", kernel, raw[idx]) / kernel.sum(axis=1)[:, None]
    adata.obsm["velocity_umap"] = velocity.astype(np.float32)

    x, y = np.meshgrid(*np.linspace(coords.min(axis=0), coords.max(axis=0), grid_res).T)
    dist, idx = tree.query(np.column_stack((x.ravel(), y.ravel())), k=k)
    sigma = np.maximum(np.median(bandwidth), 1e-6)
    kernel = np.exp(-0.5 * (dist / sigma) ** 2)
    mass = kernel.sum(axis=1)
    field = np.einsum("ij,ijk->ik", kernel, velocity[idx]) / mass.clip(min=1e-12)[:, None]
    field[mass < 0.1] = 0
    adata.uns["streamline_grid"] = {
        "x_grid": x, "y_grid": y, "u_grid": field[:, 0].reshape(x.shape),
        "v_grid": field[:, 1].reshape(y.shape),
    }
    return adata


def main() -> None:
    """Process both Step 1 cohorts and atomically publish each completed file."""
    cfg = load_config()
    output = ROOT / "data/processed"
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=2):
        for split in ("train", "test"):
            name = f"hema_{split}.h5ad"
            data = ad.read_h5ad(ROOT / "data/raw" / name)
            run_manifold_and_paga(data, cfg)
            compute_dpt_pseudotime(data)
            compute_velocity_streamlines(data, cfg.grid_res)
            with NamedTemporaryFile(dir=output, suffix=".h5ad", delete=False) as tmp:
                path = Path(tmp.name)
            try:
                data.write_h5ad(path)
                path.replace(output / name)
            finally:
                path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
