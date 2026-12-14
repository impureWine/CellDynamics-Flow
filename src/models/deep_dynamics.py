"""Multitask expression model and fixed-embedding perturbation inference."""

from pathlib import Path
from typing import NamedTuple, Self

import anndata as ad
import numpy as np
import torch
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits
from torch import Tensor, nn
from torch.nn import functional as F

from ..config_schema import ROOT, Config, load_config
from . import FATES, atomic_output, expression, targets
from .baseline_fate import BaselineFateModel


class Prediction(NamedTuple):
    """Per-cell model outputs, including logits for stable cross entropy."""

    time: Tensor
    probs: Tensor
    logits: Tensor
    latent: Tensor
    attention: Tensor


class ResBlock(nn.Module):
    """Residual MLP operating at a fixed hidden width."""

    def __init__(self, dim: int = 128, dropout: float = 0.2) -> None:
        """Build the residual branch.

        Args:
            dim: Hidden width.
            dropout: Hidden activation dropout probability.
        """
        super().__init__()
        self.branch = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.SiLU(),
                                    nn.Dropout(dropout), nn.Linear(dim, dim))

    def forward(self, x: Tensor) -> Tensor:
        """Add the learned residual to the incoming hidden state."""
        return x + self.branch(x)


class DeepFateNet(nn.Module):
    """Learn cell-specific gates and a shared 64-dimensional developmental state."""

    def __init__(self, n_genes: int, hidden_dim: int = 128, dropout: float = 0.2) -> None:
        """Construct the multitask model.

        Args:
            n_genes: Number of ordered input features.
            hidden_dim: Residual encoder width.
            dropout: Residual dropout probability.
        """
        super().__init__()
        self.theta_gate = nn.Parameter(torch.zeros(n_genes))
        self.gate = nn.Linear(n_genes, n_genes)
        self.encoder = nn.Sequential(nn.Linear(n_genes, hidden_dim), nn.SiLU(),
                                     ResBlock(hidden_dim, dropout), ResBlock(hidden_dim, dropout),
                                     nn.Linear(hidden_dim, 64))
        self.time_head = nn.Sequential(nn.Linear(64, 1), nn.Sigmoid())
        self.fate_head = nn.Sequential(nn.Linear(64, len(FATES)), nn.Softmax(dim=-1))
        self.genes: list[str] = []
        self.hidden_dim = hidden_dim
        self.dropout = dropout

    def forward(self, x: Tensor) -> Prediction:
        """Predict continuous time and ordered lineage probabilities.

        Args:
            x: Cell-by-gene normalized expression tensor.

        Returns:
            Multitask predictions and interpretable intermediate tensors.
        """
        weights = torch.sigmoid(self.gate(x) + self.theta_gate)
        z = self.encoder(x * weights)
        logits = self.fate_head[0](z)
        return Prediction(self.time_head(z).squeeze(-1), self.fate_head[1](logits),
                          logits, z, weights)

    @property
    def device(self) -> torch.device:
        """Return the device holding the model parameters."""
        return self.theta_gate.device

    def fit(self, adata: ad.AnnData, cfg: Config) -> Self:
        """Optimize both tasks and the per-cell L1 gate penalty.

        Args:
            adata: Training cohort with DPT and lineage targets.
            cfg: Optimizer and objective configuration.

        Returns:
            Fitted model in evaluation mode.
        """
        self.genes = adata.var_names.tolist()
        x = torch.as_tensor(expression(adata, self.genes), device=self.device)
        t, y = (torch.as_tensor(v, device=self.device) for v in targets(adata))
        optimizer = torch.optim.Adam(self.parameters(), lr=cfg.lr)
        self.train()
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(x), device=self.device).split(256):
                pred = self(x[idx])
                loss = (F.smooth_l1_loss(pred.time, t[idx])
                        + cfg.lambda_fate * F.cross_entropy(pred.logits, y[idx])
                        + cfg.lambda_l1 * pred.attention.sum(dim=1).mean())
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        return self.eval()

    @torch.inference_mode()
    def predict(self, adata: ad.AnnData, gene_name: str | None = None,
                fold_change: float = 1.0) -> Prediction:
        """Infer on aligned expression with optional single-feature rescaling.

        Args:
            adata: Input cohort.
            gene_name: Training feature to perturb.
            fold_change: Nonnegative multiplier on normalized expression.

        Returns:
            Detached CPU tensors in observation order.
        """
        self.eval()
        x = expression(adata, self.genes)
        if gene_name is not None:
            if not np.isfinite(fold_change) or fold_change < 0:
                raise ValueError("Expected a finite nonnegative fold change.")
            x = x.copy()
            x[:, self.genes.index(gene_name)] *= fold_change
        batches = [self(batch.to(self.device)) for batch in torch.from_numpy(x).split(512)]
        return Prediction(*(torch.cat([tensor.cpu() for tensor in column]) for column in zip(*batches)))

    def annotate(self, adata: ad.AnnData) -> None:
        """Store multitask predictions, entropy in bits and mean gate rankings.

        Args:
            adata: Cohort to update in place.
        """
        out = self.predict(adata)
        adata.obs["pseudotime_pred_deep"] = adata.obs["pseudotime_pred"] = out.time.numpy()
        adata.obsm["fate_probs_pred"] = out.probs.numpy()
        adata.obsm["X_deep_latent"] = out.latent.numpy()
        p = out.probs.double()
        adata.obs["fate_entropy"] = (-(p * (p + 1e-8).log2()).sum(1)).clamp_min(0).numpy()
        scores = out.attention.mean(0)
        order = torch.argsort(scores, descending=True)[:20]
        adata.uns["driver_genes"] = [self.genes[i] for i in order.tolist()]
        adata.uns["driver_gene_weights"] = scores[order].numpy()

    def save(self, path: Path) -> None:
        """Write weights, architecture and training feature order.

        Args:
            path: Checkpoint destination.
        """
        with atomic_output(path) as staged:
            torch.save(dict(state=self.state_dict(), genes=self.genes, hidden_dim=self.hidden_dim,
                            dropout=self.dropout, fates=list(FATES)), staged)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> Self:
        """Restore a fitted network.

        Args:
            path: Checkpoint location.
            device: Target PyTorch device.

        Returns:
            Restored evaluation-mode network.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        if checkpoint["fates"] != list(FATES):
            raise ValueError("Checkpoint lineage order differs from the project schema.")
        genes = checkpoint["genes"]
        model = cls(len(genes), checkpoint["hidden_dim"], checkpoint["dropout"]).to(device)
        model.genes = genes
        model.load_state_dict(checkpoint["state"])
        return model.eval()


def prediction_flow(adata: ad.AnnData, prediction: Prediction) -> ad.AnnData:
    """Interpolate predicted developmental flow in the cohort's fixed UMAP frame."""
    from ..trajectory_analysis import compute_velocity_streamlines

    field = ad.AnnData(shape=(adata.n_obs, 0))
    field.obsm["X_umap"] = adata.obsm["X_umap"]
    field.obs["dpt_pseudotime"] = prediction.time.numpy()
    neighbors = adata.uns.get("neighbors", {}).get("params", {}).get("n_neighbors", 20)
    k = min(neighbors, adata.n_obs - 1)
    graph = kneighbors_graph(prediction.latent.numpy(), k, include_self=False)
    field.obsp["connectivities"] = graph.maximum(graph.T)
    return compute_velocity_streamlines(field)


def simulate_gene_perturbation(model: DeepFateNet, adata: ad.AnnData, gene_name: str,
                               fold_change: float = 0.0) -> ad.AnnData:
    """Compare control and perturbed predictions on the original UMAP coordinates.

    Args:
        model: Trained network.
        adata: Embedded cohort containing stem/progenitor observations.
        gene_name: Exact training feature identifier.
        fold_change: Multiplier on the model input, with zero denoting knockout.

    Returns:
        Cohort copy with matched control and perturbed fields, perturbed predictions
        and mean paired probability shifts for stem/progenitor cells in FATES order.
    """
    stem = np.asarray(adata.obs["lineage_fate"] == FATES[0])
    if not stem.any() or adata.n_obs < 2:
        raise ValueError("Perturbation requires stem/progenitor cells and at least two cells.")
    control = model.predict(adata)
    pert = model.predict(adata, gene_name, fold_change)
    result = adata.copy()
    for suffix, out in (("control", control), ("pert", pert)):
        field = prediction_flow(adata, out)
        result.obsm[f"velocity_umap_{suffix}"] = field.obsm["velocity_umap"]
        result.uns[f"streamline_grid_{suffix}"] = field.uns["streamline_grid"]
        result.obs[f"pseudotime_pred_{suffix}"] = out.time.numpy()
        result.obsm[f"fate_probs_pred_{suffix}"] = out.probs.numpy()
    result.obsm["X_deep_latent_pert"] = pert.latent.numpy()
    delta = (pert.probs - control.probs).numpy()[stem].mean(axis=0)
    result.uns["perturbation"] = dict(gene=gene_name, fold_change=float(fold_change),
                                      fates=list(FATES), delta_mean_fate_probs=delta)
    return result


def main() -> None:
    """Fit on the training split, annotate both cohorts and persist fitted models."""
    cfg = load_config()
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    root = ROOT / "data/processed"
    train = ad.read_h5ad(root / "hema_train.h5ad")
    test = ad.read_h5ad(root / "hema_test.h5ad")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with threadpool_limits(limits=4):
        baseline = BaselineFateModel().fit(train)
        net = DeepFateNet(train.n_vars, cfg.hidden_dim, cfg.dropout).to(device).fit(train, cfg)
        for cohort in (train, test):
            baseline.predict(cohort)
            net.annotate(cohort)
        baseline.save(root / "models/baseline_fate.joblib")
        net.save(root / "models/deep_dynamics.pt")
        for split, cohort in (("train", train), ("test", test)):
            with atomic_output(root / f"hema_{split}.h5ad") as staged:
                cohort.write_h5ad(staged)
    print(f"Trained on {train.n_obs} cells for {cfg.epochs} epochs using {device}.")


if __name__ == "__main__":
    main()
