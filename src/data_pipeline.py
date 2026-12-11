"""Build raw hematopoiesis cohorts with normalized expression and count layers."""

import argparse
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy import sparse
from scipy.special import expit

from .config_schema import ROOT, load_config

FATES = ("Stem_Progenitor", "Erythroid_Lineage", "Myeloid_Lineage", "Lymphoid_Lineage")
TYPES = ("HSC", "MPP", "MEP", "Erythrocyte", "GMP", "Monocyte", "CLP", "Lymphoid_Prog")
MARKERS = (
    ("CD34", "KIT", "HOXA9", "MEIS1"),
    ("GATA1", "KLF1", "HBB", "TFRC", "EPO"),
    ("SPI1", "MPO", "CEBPA", "CSF1R", "LYZ"),
    ("PAX5", "TCF7", "IL7R", "CD19", "RAG1"),
)


def _prepare(data: ad.AnnData, types: NDArray[np.str_]) -> ad.AnnData:
    """Attach ontology and log-normalize counts to 10,000 per nonempty cell.

    Args:
        data: Annotated raw expression matrix.
        types: Standard cell types aligned to observation order.

    Returns:
        Annotated object with a separate count layer.
    """
    counts = sparse.csr_matrix(data.X)
    if not np.all(np.isfinite(counts.data) & (counts.data >= 0) &
                  (counts.data == np.floor(counts.data))):
        raise ValueError("Expected nonnegative integer counts.")
    data.layers["counts"] = counts.astype(np.int32)
    totals = np.asarray(counts.sum(axis=1)).ravel()
    expr = counts.astype(np.float32).multiply((10000 / totals.clip(min=1))[:, None]).tocsr()
    data.X = expr.astype(np.float32).log1p()
    labels = pd.Categorical(types, categories=TYPES)
    if (labels.codes < 0).any():
        raise ValueError("Unrecognized cell type.")
    data.obs["cell_type"] = labels
    data.obs["lineage_fate"] = pd.Categorical.from_codes(labels.codes // 2, categories=FATES)
    return data


def load_real_hematopoiesis(save_dir: Path) -> ad.AnnData:
    """Load Paul15 and retain clusters represented by the dashboard ontology.

    Args:
        save_dir: Directory for Scanpy's Paul15 download cache.

    Returns:
        Erythroid, MEP, GMP and monocyte observations with original cluster labels.
    """
    import scanpy as sc

    save_dir.mkdir(parents=True, exist_ok=True)
    previous = sc.settings.datasetdir
    try:
        sc.settings.datasetdir = save_dir
        data = sc.datasets.paul15()
    finally:
        sc.settings.datasetdir = previous
    suffix = data.obs["paul15_clusters"].astype(str).str.replace(r"^\d+", "", regex=True)
    mapping = {"Ery": "Erythrocyte", "MEP": "MEP", "GMP": "GMP", "Mo": "Monocyte"}
    keep = suffix.isin(mapping)
    cohort = data[keep].copy()
    root_name = data.obs_names[int(data.uns["iroot"])]
    if root_name in cohort.obs_names:
        cohort.uns["iroot"] = int(cohort.obs_names.get_loc(root_name))
    else:
        cohort.uns.pop("iroot")
    cohort.uns["excluded_paul15_clusters"] = sorted(set(data.obs.loc[~keep, "paul15_clusters"]))
    cohort.var_names_make_unique()
    return _prepare(cohort, suffix[keep].map(mapping).to_numpy(dtype=str))


def generate_synthetic_hematopoiesis(
    n_cells: int = 1800, n_genes: int = 600, batch_id: str = "Batch_1", seed: int = 42
) -> ad.AnnData:
    """Sample a shared trunk and three differentiating expression programs.

    Args:
        n_cells: Number of independent cells.
        n_genes: Total features, including the 19 named markers.
        batch_id: Batch_1 or depth-attenuated Batch_2.
        seed: Seed shared across batches for reproducible feature programs.

    Returns:
        Count and normalized expression with latent time and manifold ground truth.
    """
    names = [name for group in MARKERS for name in group]
    if n_cells < 1 or n_genes < len(names) or batch_id not in ("Batch_1", "Batch_2"):
        raise ValueError("Expected positive cell count, at least 19 genes and Batch_1 or Batch_2.")
    genes = np.random.default_rng([seed, 0])
    rng = np.random.default_rng([seed, 1 + int(batch_id == "Batch_2")])
    t = rng.beta(1.2, 1.2, n_cells)
    branch = rng.integers(0, 3, n_cells)
    progress = np.maximum(t - 0.28, 0) / 0.72
    spread = progress ** 1.35
    angles = 2 * np.pi * branch / 3
    manifold = np.column_stack((t, spread * np.cos(angles), spread * np.sin(angles)))
    types = np.where(t < 0.28, (t >= 0.14).astype(int),
                     2 + 2 * branch + (t >= 0.65))
    activation = expit(10 * (progress - 0.42)) - expit(-4.2)
    arms = activation[:, None] * (branch[:, None] == np.arange(3))
    programs = np.column_stack((np.exp(-4 * t), arms))
    family = np.repeat(np.arange(4), [len(group) for group in MARKERS])
    family = np.concatenate((family, genes.integers(0, 4, n_genes - len(names))))
    means = 0.45 + programs[:, family] * genes.uniform(6, 15, n_genes)
    means[:, names.index("GATA1")] /= 1 + 4 * arms[:, 1]
    means[:, names.index("SPI1")] /= 1 + 4 * arms[:, 0]
    # Overlapping temporal modules encode local neighborhoods along each arm.
    extra = n_genes - len(names)
    centers = genes.uniform(0, 1, extra)
    pulse = np.exp(-0.5 * ((t[:, None] - centers) / 0.13) ** 2)
    means[:, len(names):] += pulse * genes.uniform(2, 7, extra)
    means *= rng.lognormal(0, 0.22, n_cells)[:, None]
    if batch_id == "Batch_2":
        means *= 0.62 * rng.lognormal(0, 0.2, n_genes)
    counts = rng.negative_binomial(6, 6 / (6 + means)).astype(np.int32)
    if batch_id == "Batch_2":
        counts[rng.random(counts.shape) < 0.18 / (1 + means)] = 0
    names.extend(f"Gene_{i:04d}" for i in range(extra))
    obs = pd.DataFrame({"true_time": t, "batch_id": batch_id},
                       index=[f"{batch_id}_{i:05d}" for i in range(n_cells)])
    data = ad.AnnData(sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=names))
    data.obsm["X_latent"] = manifold.astype(np.float32)
    return _prepare(data, np.asarray(TYPES)[types])


def main() -> None:
    """Write the selected cohort under the project's raw data directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("synthetic", "real"), default="synthetic")
    args = parser.parse_args()
    config = load_config()
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    if args.mode == "real":
        load_real_hematopoiesis(raw).write_h5ad(raw / "paul15.h5ad")
        return
    for batch, split in (("Batch_1", "train"), ("Batch_2", "test")):
        data = generate_synthetic_hematopoiesis(n_genes=config.n_top_genes,
                                                batch_id=batch, seed=config.seed)
        data.write_h5ad(raw / f"hema_{split}.h5ad")


if __name__ == "__main__":
    main()
