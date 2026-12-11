"""Offline regression tests for trajectories, perturbations and scientific metrics."""

import anndata as ad
import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from src.config_schema import load_config
from src.data_pipeline import FATES, generate_synthetic_hematopoiesis
from src.models.deep_dynamics import DeepFateNet, simulate_gene_perturbation
from src.scientific_eval import future_labels, prediction_metrics, topology_scores
from src.trajectory_analysis import (
    compute_dpt_pseudotime, compute_velocity_streamlines, run_manifold_and_paga,
)


@pytest.fixture(scope="module")
def trajectory() -> ad.AnnData:
    """Build a small independent cohort through the production trajectory pipeline."""
    cfg = load_config()
    a = generate_synthetic_hematopoiesis(320,80,seed=cfg.seed)
    with threadpool_limits(limits=2):
        run_manifold_and_paga(a,cfg)
        compute_dpt_pseudotime(a)
        compute_velocity_streamlines(a)
    return a


def test_trifurcation() -> None:
    """Check the shared trunk, three distinct rays and replayed branch assignments."""
    a = generate_synthetic_hematopoiesis(400,60,batch_id="Batch_2")
    stem = a.obs.true_time < .28
    assert np.array_equal(stem,a.obs.lineage_fate == FATES[0])
    yz = a.obsm["X_latent"][:,1:]
    assert np.all(yz[stem]==0)
    rays = yz[~stem]/np.linalg.norm(yz[~stem],axis=1)[:,None]
    assert len(np.unique(rays.round(3),axis=0))==3
    assert len(np.unique(future_labels(a,42)))==3
    with pytest.raises(ValueError):
        future_labels(a,99)


def test_dpt(trajectory: ad.AnnData) -> None:
    """Verify finite unit-interval DPT and zero time at the HSC root."""
    times = trajectory.obs.dpt_pseudotime
    assert times.between(0,1).all()
    assert times.min()==0 and times.max()==1
    root = trajectory.uns["iroot"]
    assert times.iloc[root]==0 and trajectory.obs.cell_type.iloc[root]=="HSC"


def test_grid(trajectory: ad.AnnData) -> None:
    """Validate grid geometry, finite velocity and nonempty support."""
    grid = trajectory.uns["streamline_grid"]
    assert all(np.shape(v)==(25,25) and np.isfinite(v).all() for v in grid.values())
    assert np.all(np.diff(grid["x_grid"],axis=1)>0)
    assert np.all(np.diff(grid["y_grid"],axis=0)>0)
    assert np.any(np.hypot(grid["u_grid"],grid["v_grid"])>0)


def test_knockout_probabilities(trajectory: ad.AnnData) -> None:
    """Fit a small network and check paired predictions through the knockout engine."""
    cfg = load_config().model_copy(update={"epochs":2})
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)
    model = DeepFateNet(trajectory.n_vars,32).fit(trajectory,cfg)
    result = simulate_gene_perturbation(model,trajectory,"GATA1")
    for key in ("fate_probs_pred_control","fate_probs_pred_pert"):
        p = result.obsm[key]
        assert p.shape==(trajectory.n_obs,4)
        assert (p>=0).all() and np.allclose(p.sum(1),1)
    assert not np.array_equal(result.obsm["fate_probs_pred_control"],result.obsm["fate_probs_pred_pert"])
    assert abs(result.uns["perturbation"]["delta_mean_fate_probs"].sum())<1e-6


def test_metric_definitions() -> None:
    """Verify perfect predictions, reversed ranks and known Brier and graph errors."""
    t = np.linspace(0,1,8)
    y = np.tile(np.arange(4),2)
    metrics = prediction_metrics(t,t,y,np.eye(4)[y])
    for key in ("Spearman","Kendall","Macro_F1","AUROC"):
        assert metrics[key]==pytest.approx(1)
    for key in ("RMSE","MAE","Brier"):
        assert metrics[key]==0
    poor = prediction_metrics(t,t[::-1],y,np.full((len(y),4),.25))
    assert poor["Brier"]==pytest.approx(.75)
    assert poor["Spearman"]==pytest.approx(-1)
    assert poor["AUROC"]==pytest.approx(.5)
    graph = np.array([[0.,1.],[1.,0.]])
    cosine, distance = topology_scores(graph,graph/2)
    assert cosine==pytest.approx(1) and distance==pytest.approx(np.sqrt(.5))
