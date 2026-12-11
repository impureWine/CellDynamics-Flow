"""Evaluate frozen predictions and pooled synthetic hematopoiesis topology."""

from pathlib import Path

import anndata as ad
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
from numpy.typing import NDArray
from scipy.special import xlogy
from scipy.stats import kendalltau, spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, roc_auc_score, silhouette_samples
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from .config_schema import ROOT, load_config
from .data_pipeline import FATES, TYPES
from .models import atomic_output, expression

Array = NDArray[np.generic]
MODELS = {"Baseline": ("pseudotime_pred_baseline", "fate_probs_pred_baseline"),
          "DeepFateNet": ("pseudotime_pred_deep", "fate_probs_pred")}
COLORS = ["#95BCE5", "#F39DA0"]


def prediction_metrics(t: Array, pred: Array, y: Array, probs: Array) -> dict[str, float]:
    """Score time and ordered four-class probabilities against known labels.

    Args:
        t: Reference DPT.
        pred: Predicted pseudotime.
        y: Integer fate indices.
        probs: Cell-by-fate probability matrix.

    Returns:
        Rank correlations, time errors and macro classification metrics.
    """
    if probs.shape != (len(y), 4) or not np.allclose(probs.sum(1), 1, atol=1e-5):
        raise ValueError("Expected four probabilities summing to one per cell.")
    if not np.all((probs >= 0) & (probs <= 1)):
        raise ValueError("Invalid probabilities.")
    onehot = np.eye(4)[y]
    return dict(Spearman=spearmanr(t,pred).statistic, Kendall=kendalltau(t,pred).statistic,
                RMSE=np.sqrt(np.mean((t-pred)**2)), MAE=np.mean(np.abs(t-pred)),
                Macro_F1=f1_score(y,probs.argmax(1),average="macro",labels=np.arange(4)),
                AUROC=roc_auc_score(onehot,probs,average="macro"),
                Brier=np.square(probs-onehot).sum(1).mean())


def future_labels(a: ad.AnnData, seed: int) -> Array:
    """Replay the simulator assignment after verifying cell IDs, time and branch.

    Args:
        a: Complete Step 1 synthetic batch.
        seed: Original simulator seed.

    Returns:
        Three-way future lineage indices aligned to input observations.
    """
    batches = a.obs.batch_id.unique()
    if len(batches) != 1 or batches[0] not in ("Batch_1","Batch_2"):
        raise ValueError("Expected a complete synthetic batch.")
    batch = batches[0]
    ids = pd.Index([f"{batch}_{i:05d}" for i in range(a.n_obs)])
    order = ids.get_indexer(a.obs_names)
    if min(order) < 0 or not a.obs_names.is_unique:
        raise ValueError("Cannot replay synthetic cell identities.")
    rng = np.random.default_rng([seed, 1 + int(batch == "Batch_2")])
    time = rng.beta(1.2,1.2,a.n_obs)[order]
    branch = rng.integers(0,3,a.n_obs)[order]
    expected = np.asarray(FATES)[np.where(time < .28,0,branch+1)]
    if not np.array_equal(time,a.obs.true_time) or not np.array_equal(expected,a.obs.lineage_fate):
        raise ValueError("Simulator replay disagrees with stored annotations.")
    return branch


def mixing(pc: Array, batch: Array, types: Array) -> dict[str,float]:
    """Compute cell-type-balanced silhouette mixing and median perplexity-30 iLISI.

    Args:
        pc: Joint cell coordinates.
        batch: Binary batch indices.
        types: Cell-type annotations.

    Returns:
        Batch ASW mixing score and inverse Simpson effective batch count.
    """
    scores = []
    for label in np.unique(types):
        mask = types == label
        s = silhouette_samples(pc[mask],batch[mask])
        scores.append(1 - np.abs(s).mean())
    distances, indices = NearestNeighbors(n_neighbors=90).fit(pc).kneighbors()
    distances -= distances.min(axis=1,keepdims=True)
    lo = np.zeros((len(pc),1))
    hi = np.ones_like(lo)
    for _ in range(64):
        weights = np.exp(-hi * distances)
        weights /= weights.sum(1,keepdims=True)
        broad = -xlogy(weights,weights).sum(1,keepdims=True) > np.log(30)
        if not broad.any():
            break
        hi = np.where(broad,2*hi,hi)
    for _ in range(40):
        beta = (hi+lo)/2
        weights = np.exp(-beta*distances)
        weights /= weights.sum(1,keepdims=True)
        broad = -xlogy(weights,weights).sum(1,keepdims=True) > np.log(30)
        lo, hi = np.where(broad,beta,lo), np.where(broad,hi,beta)
    p = (weights * batch[indices]).sum(1)
    return dict(Batch_ASW=np.mean(scores),iLISI=np.median(1/(p*p+(1-p)**2)))


def topology_scores(a: Array, b: Array) -> tuple[float,float]:
    """Return upper-triangle cosine and full symmetric Frobenius distance."""
    idx = np.triu_indices_from(a,1)
    x,y = a[idx], b[idx]
    return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y))), float(np.linalg.norm(a-b))


def batch_analysis(train: ad.AnnData, test: ad.AnnData) -> tuple[pd.DataFrame,list[Array]]:
    """Recompute joint 30-PC neighborhoods and PAGA before and after alignment."""
    cfg = load_config()
    genes = train.var_names.tolist()
    x = np.vstack([expression(a,genes) for a in (train,test)])
    types = np.concatenate([a.obs.cell_type for a in (train,test)])
    batch = np.repeat([0,1],[train.n_obs,test.n_obs])
    results, graphs = [], []
    for method in ("Uncorrected","Batch Z-score"):
        if method == "Batch Z-score":
            for b in (0,1):
                mask = batch == b
                values = x[mask]
                x[mask] = (values-values.mean(0))/values.std(0).clip(min=1e-6)
        pc = PCA(30,svd_solver="randomized",random_state=cfg.seed).fit_transform(x)
        graph = ad.AnnData(pc)
        graph.obs["cell_type"] = pd.Categorical(types,categories=TYPES)
        sc.pp.neighbors(graph,use_rep="X",n_neighbors=cfg.n_neighbors,random_state=cfg.seed)
        sc.tl.paga(graph,groups="cell_type")
        graphs.append(graph.uns["paga"]["connectivities"].toarray())
        results.append(dict(Method=method,**mixing(pc,batch,types)))
    return pd.DataFrame(results),graphs


def figures(scores: pd.DataFrame, early: pd.DataFrame, graphs: list[Array], path: Path) -> None:
    """Export three comparative figures at 360 dpi using shared Clean Lab colors."""
    sns.set_theme(style="ticks",context="paper",rc={"axes.labelcolor":"#0F172A"})
    path.mkdir(parents=True,exist_ok=True)
    for filename, frame, metrics in (
        ("pseudotime",scores,["Spearman","Kendall","RMSE","MAE"]),
        ("fate",scores,["Macro_F1","AUROC","Brier","Early accuracy"]),
    ):
        fig, axes = plt.subplots(1,4,figsize=(10,3.2),layout="constrained")
        for ax, metric in zip(axes,metrics):
            table = frame if metric != "Early accuracy" else early[early.Stage=="Full window"]
            sns.barplot(data=table,x="Split",y=metric,hue="Model",palette=COLORS,
                        errorbar=None,ax=ax,saturation=1)
            ax.set(xlabel="",ylabel=metric.replace("_"," "))
            if metric in ("Spearman","Kendall","AUROC","Macro_F1","Early accuracy"):
                ax.set_ylim(0,1.05)
            ax.legend_.remove()
        handles,labels = axes[0].get_legend_handles_labels()
        fig.legend(handles,labels,loc="outside upper center",ncol=2,frameon=False)
        sns.despine(fig)
        fig.savefig(path/f"{filename}.png",dpi=360)
        plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(11,4),layout="constrained")
    for ax,graph,title in zip(axes,[*graphs,graphs[1]-graphs[0]],
                              ["Uncorrected","Batch Z-score","Weight change"]):
        change = title=="Weight change"
        sns.heatmap(graph,ax=ax,square=True,vmin=-1 if change else 0,vmax=1,
                    cmap=sns.diverging_palette(240,10,as_cmap=True) if change else
                    sns.light_palette("#456D98",as_cmap=True),
                    xticklabels=TYPES,yticklabels=TYPES if ax==axes[0] else False,
                    cbar_kws={"shrink":.55})
        ax.set_title(title)
        ax.tick_params(axis="x",rotation=90)
    fig.savefig(path/"topology.png",dpi=360)
    plt.close(fig)


def table(frame: pd.DataFrame) -> str:
    """Render a numeric Markdown table without optional formatter dependencies."""
    rows = [frame.columns.tolist(),["---"]*len(frame.columns)]
    for row in frame.itertuples(index=False,name=None):
        rows.append([f"{v:.4f}" if isinstance(v,float) else str(v) for v in row])
    return "\n".join("| "+" | ".join(row)+" |" for row in rows)


def main() -> None:
    """Evaluate frozen cohorts and publish figures and a reproducible Markdown report."""
    seed = load_config().seed
    cohorts = [ad.read_h5ad(ROOT/f"data/processed/hema_{s}.h5ad") for s in ("train","test")]
    records, windows = [], []
    for split,a in zip(("Train","Test"),cohorts):
        branch = future_labels(a,seed)
        y = pd.Categorical(a.obs.lineage_fate,categories=FATES).codes
        time = a.obs.true_time.to_numpy()
        window = (time>=.15)&(time<=.38)
        for model,(tk,pk) in MODELS.items():
            probs = a.obsm[pk]
            metrics = prediction_metrics(a.obs.dpt_pseudotime.to_numpy(),a.obs[tk].to_numpy(),y,probs)
            records.append(dict(Split=split,Model=model,**metrics))
            terminal = probs[:,1:]
            # Give tied terminal predictions fractional credit under random tie-breaking.
            best = terminal == terminal.max(1,keepdims=True)
            credit = best[np.arange(len(y)),branch]/best.sum(1)
            for stage,mask in (("Full window",window),("Pre-fork",window&(time<.28)),
                               ("Post-fork",window&(time>=.28))):
                windows.append({"Split":split,"Model":model,"Stage":stage,"Cells":int(mask.sum()),
                                "Early accuracy":credit[mask].mean()})
    scores,early = pd.DataFrame(records),pd.DataFrame(windows)
    mix,graphs = batch_analysis(*cohorts)
    cos,frob = topology_scores(*graphs)
    figures(scores,early,graphs,ROOT/"docs/figures")
    independent = early[(early.Split=="Test") & (early.Stage=="Full window")]
    delta = independent.iloc[1]["Early accuracy"] - independent.iloc[0]["Early accuracy"]
    parts = ["# CellDynamics Flow · 跨批次科学评估",
             "两个独立合成批次各含 "+str(cohorts[0].n_obs)+" 个细胞。模型仅在 Batch_1 拟合，直接回读 Step 3 的冻结预测；Batch_2 含深度衰减、额外零值和基因偏移。",
             "## 拟时间与命运预测",table(scores),
             "时间参考为各批次独立计算的 DPT。四类命运包含干祖状态。AUROC 取单类对其余类的宏平均；Brier 对四类平方概率误差求和后对细胞平均，越低越好。",
             "![伪时间比较](docs/figures/pseudotime.png)","## 早期终末谱系识别",table(early),
             f"按合成真实时间取闭区间 [0.15, 0.38]，在 0.28 分层。按 Step 1 的种子与细胞 ID 重放潜在终末谱系，并核对全部采样时间与分叉后标签。两模型仅在三个终末输出中选择预测，相同最高概率按并列数分配正确分。测试窗内 DeepFateNet 相对 Baseline 的准确率差为 {delta*100:+.2f} 个百分点。",
             "模拟器在分叉前随机分配未来谱系，三个分支的表达程序此时均为零，预期识别水平为 1/3。分叉后谱系信号逐渐出现。窗口汇总同时包含这两种阶段，单次合成批次的差值不能确立真实细胞的提前预警能力。",
             "![命运与早期窗口比较](docs/figures/fate.png)","## 批次混匀与 PAGA 结构",table(mix),
             f"在共同基因顺序下合并两批数据，分别使用原始对数标准化表达与批次内逐基因 Z-score，独立计算 30 维 PCA 和 20 近邻 PAGA。Batch ASW 取各细胞类型内 1 − 平均绝对批次轮廓系数，再对类型等权平均（越接近 1 越好）。iLISI 在 90 个非自身近邻上以困惑度 30 拟合局部权重，报告逆 Simpson 指数中位数（两批充分混匀时接近 2）。",
             f"固定八类亚群顺序后，校正前后 PAGA 上三角边权余弦为 **{cos:.4f}**，完整矩阵 Frobenius 距离为 **{frob:.4f}**。热图展示各条边的实际变化。整体相似度衡量两张推断图的一致性，真实造血分支的验证仍需独立谱系示踪。",
             "![PAGA 边权及其变化](docs/figures/topology.png)"]
    report="\n\n".join(parts)+"\n"
    with atomic_output(ROOT/"EVALUATION_REPORT.md") as target:
        target.write_text(report,encoding="utf-8")
    print(scores.to_string(index=False),early.to_string(index=False),mix.to_string(index=False),
          f"cosine={cos:.5f}, Frobenius={frob:.5f}",sep="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
