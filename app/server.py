"""FastAPI endpoints and shared local data access for the trajectory dashboard."""

from functools import lru_cache
from typing import Any, Literal

import anndata as ad
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from scipy import sparse
from scipy.stats import spearmanr, t
from sklearn.metrics import f1_score

from src.config_schema import ROOT
from src.data_pipeline import FATES
from src.models.deep_dynamics import DeepFateNet, prediction_flow, simulate_gene_perturbation

app = FastAPI(title="CellDynamics Flow", version="1.0")
DATA = ROOT / "data/processed"
DATASETS = {"train": "hema_train", "test": "hema_test"}
# Named transcription factors among the simulated marker programs.
TFS = {"HOXA9", "MEIS1", "GATA1", "KLF1", "SPI1", "CEBPA", "PAX5", "TCF7"}
Payload = dict[str, Any]


class Perturbation(BaseModel):
    """Single-gene model input perturbation."""

    gene_name: str = Field(min_length=1)
    mode: Literal["knockout", "overexpress"]


@lru_cache(maxsize=2)
def cohort(dataset_name: str) -> ad.AnnData:
    """Load one named cohort into the read-only data cache."""
    stem = DATASETS.get(dataset_name)
    if stem is None:
        raise HTTPException(404, "Unknown dataset. Choose train or test.")
    path = DATA / f"{stem}.h5ad"
    if not path.is_file():
        raise HTTPException(503, "Processed cohort missing. Run Steps 1–3.")
    return ad.read_h5ad(path)


@lru_cache(maxsize=1)
def network() -> DeepFateNet:
    """Load the trained network on the available inference device."""
    path = DATA / "models/deep_dynamics.pt"
    if not path.is_file():
        raise HTTPException(503, "DeepFateNet checkpoint missing. Run Step 3.")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    return DeepFateNet.load(path, "cuda" if torch.cuda.is_available() else "cpu")


def arrays(mapping: Payload) -> Payload:
    """Convert an H5AD dictionary of arrays to JSON-compatible lists."""
    return {key: np.asarray(value).tolist() for key, value in mapping.items()}


@app.get("/api/v1/health")
def health() -> Payload:
    """Report service liveness and cohort availability."""
    return {"status": "ok", "datasets": [k for k, v in DATASETS.items()
                                        if (DATA / f"{v}.h5ad").is_file()]}


@app.get("/api/v1/trajectory/{dataset_name}/overview")
@lru_cache(maxsize=2)
def overview(dataset_name: str) -> Payload:
    """Return cell-aligned visualization arrays, topology and evaluation metrics."""
    return describe(cohort(dataset_name), network())


def describe(a: ad.AnnData, model: DeepFateNet | None) -> Payload:
    """Build dashboard data with optional predictions from a compatible model."""
    obs = a.obs
    dpt = obs["dpt_pseudotime"]
    grid = arrays(a.uns["streamline_grid"])
    data = dict(umap=a.obsm["X_umap"].tolist(), pseudotime=dpt.tolist(), fate_probs=None,
                fates=list(FATES), entropy=None, model_genes=[],
                cell_type=obs.cell_type.tolist(), lineage=obs.lineage_fate.astype(object).fillna("Unassigned").tolist(),
                genes=a.var_names.tolist(), paga_graph=arrays(a.uns["paga_graph"]),
                streamline_grid=grid, control_grid=grid, drivers=[], weights=[], top_tf=None,
                spearman=None, stem_f1=None)
    if model is not None:
        prediction = model.predict(a)
        weights = prediction.attention.mean(0).numpy()
        control = prediction_flow(a, prediction)
        tf = [model.genes[i] for i in weights.argsort()[::-1] if model.genes[i] in TFS]
        rho = spearmanr(dpt, obs["pseudotime_pred"]).statistic
        probs = a.obsm["fate_probs_pred"]
        known = obs.lineage_fate.isin(FATES)
        stem = obs.lineage_fate == FATES[0]
        f1 = f1_score(stem[known], probs.argmax(1)[known] == 0, zero_division=0) if stem.any() else None
        data.update(fate_probs=probs.tolist(), entropy=obs.fate_entropy.tolist(),
                    model_genes=model.genes if stem.any() else [],
                    control_grid=arrays(control.uns["streamline_grid"]),
                    drivers=list(a.uns["driver_genes"][:12]),
                    weights=a.uns["driver_gene_weights"][:12].tolist(),
                    top_tf=tf[0] if tf else None, stem_f1=f1,
                    spearman=float(rho) if np.isfinite(rho) else None)
    return data


@app.post("/api/v1/trajectory/{dataset_name}/perturb")
def perturb(dataset_name: str, request: Perturbation) -> Payload:
    """Return paired stem-cell probability shifts and matched latent-space fields."""
    return describe_perturbation(cohort(dataset_name), network(), request)


def describe_perturbation(a: ad.AnnData, model: DeepFateNet, request: Perturbation) -> Payload:
    """Run one perturbation and serialize its paired comparison."""
    if request.gene_name not in a.var_names or request.gene_name not in model.genes:
        raise HTTPException(404, "Unknown model feature.")
    scale = 0.0 if request.mode == "knockout" else 3.0
    result = simulate_gene_perturbation(model, a, request.gene_name, scale)
    return dict(fates=list(FATES), delta=result.uns["perturbation"]["delta_mean_fate_probs"].tolist(),
                streamline_grid=arrays(result.uns["streamline_grid_pert"]),
                control_grid=arrays(result.uns["streamline_grid_control"]))


@app.get("/api/v1/trajectory/{dataset_name}/gene_trend/{gene_name}")
def gene_trend(dataset_name: str, gene_name: str) -> Payload:
    """Return expression and fitted branch trends for a bundled cohort."""
    return describe_trend(cohort(dataset_name), gene_name)


def describe_trend(a: ad.AnnData, gene_name: str) -> Payload:
    """Fit branchwise cubic mean curves with pointwise 95% OLS intervals.

    Each fit includes the shared stem compartment and one annotated lineage.
    Predictions are restricted to the observed pseudotime range of that path.
    """
    if gene_name not in a.var_names:
        raise HTTPException(404, "Unknown gene.")
    x = a[:, gene_name].X
    y = np.asarray(x.toarray() if sparse.issparse(x) else x).ravel()
    curves = {}
    for fate in FATES[1:]:
        keep = a.obs.lineage_fate.isin([FATES[0], fate])
        time = a.obs.dpt_pseudotime[keep].to_numpy(dtype=float)
        if not (a.obs.lineage_fate == fate).any() or len(time) < 5:
            continue
        design = np.polynomial.legendre.legvander(2 * time - 1, 3)
        beta, _, rank, _ = np.linalg.lstsq(design, y[keep], rcond=None)
        grid = np.linspace(time.min(), time.max(), 80)
        basis = np.polynomial.legendre.legvander(2 * grid - 1, 3)
        mean = basis @ beta
        dof = len(time) - rank
        variance = np.sum((y[keep] - design @ beta) ** 2) / dof
        leverage = np.sum((basis @ np.linalg.pinv(design.T @ design)) * basis, axis=1)
        band = t.ppf(.975, dof) * np.sqrt(variance * leverage.clip(min=0))
        curves[fate] = arrays(dict(time=grid, mean=mean, lower=mean-band, upper=mean+band))
    return dict(gene=gene_name, expression=y.tolist(), curves=curves)
