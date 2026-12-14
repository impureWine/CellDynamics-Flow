"""Interactive hematopoiesis dashboard with interchangeable local and HTTP reads."""

import json
import logging
import os
import sys
from hashlib import sha256
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

import numpy as np
import plotly.figure_factory as ff
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
API = os.getenv("CELLFLOW_API_URL", "http://127.0.0.1:8000").rstrip("/")
PALETTE = ["#94A3B8", "#F39DA0", "#95BCE5", "#A3C9A8"]
RAMP = ["#95BCE5", "#C4B5FD", "#F39DA0"]
PRIORITY = ["GATA1", "SPI1", "PAX5", "CD34", "KLF1", "MPO"]
Payload = dict[str, Any]


def fetch(source: str, dataset: str, action: str, gene: str = "", mode: str = "") -> Payload:
    """Read an overview, trend or perturbation through the selected transport."""
    if source == "Upload":
        from app import server

        cohort = st.session_state["uploaded_cohort"]
        if action == "overview":
            return cohort.overview
        if action == "gene_trend":
            return server.describe_trend(cohort.adata, gene)
        key = (dataset, gene, mode)
        cached = st.session_state.get("uploaded_perturbation")
        if cached is None or cached[0] != key:
            result = server.describe_perturbation(
                cohort.adata, cohort.model, server.Perturbation(gene_name=gene, mode=mode)
            )
            st.session_state["uploaded_perturbation"] = (key, result)
            return result
        return cached[1]
    return fetch_demo(source, dataset, action, gene, mode)


@st.cache_data(max_entries=80, ttl=300, show_spinner=False)
def fetch_demo(source: str, dataset: str, action: str, gene: str, mode: str) -> Payload:
    """Cache only the bundled cohorts, which can be shared across sessions."""
    if source == "Local":
        from app import server

        if action == "overview":
            return server.overview(dataset)
        if action == "gene_trend":
            return server.gene_trend(dataset, gene)
        return server.perturb(dataset, server.Perturbation(gene_name=gene, mode=mode))
    url = f"{API}/api/v1/trajectory/{dataset}/{action}"
    if action == "gene_trend":
        url += "/" + quote(gene, safe="")
    body = json.dumps(dict(gene_name=gene, mode=mode)).encode() if action == "perturb" else None
    with urlopen(Request(url, data=body, headers={"Content-Type": "application/json"}),
                 timeout=120) as response:
        return json.load(response)


def style(fig: go.Figure, height: int) -> go.Figure:
    """Apply shared chart spacing and laboratory palette."""
    fig.update_layout(template="plotly_white", height=height, paper_bgcolor="#FFFFFF",
                      plot_bgcolor="#FFFFFF", margin=dict(l=12,r=16,t=14,b=12),
                      font=dict(family="Inter, sans-serif", size=12, color="#0F172A"),
                      legend=dict(orientation="h", y=1.03, yanchor="bottom", font_size=11))
    fig.update_xaxes(automargin=True, gridcolor="#E2E8F0")
    fig.update_yaxes(automargin=True, gridcolor="#E2E8F0")
    return fig


def chart(fig: go.Figure, key: str, dataset: str) -> None:
    """Enable wheel zoom and keep the view while controls update a cohort."""
    if st.session_state.get("dark_mode", False):
        fig.update_layout(template="plotly_dark", paper_bgcolor="#172339",
                          plot_bgcolor="#172339", font_color="#F1F5F9")
        fig.update_xaxes(gridcolor="#334155", zerolinecolor="#64748B")
        fig.update_yaxes(gridcolor="#334155", zerolinecolor="#64748B")
        fig.update_annotations(bgcolor="#253650", bordercolor="#64748B",
                               font_color="#F1F5F9")
    fig.update_layout(uirevision=dataset)
    st.plotly_chart(fig, key=key, theme=None, use_container_width=True,
                    config={"scrollZoom": True, "displaylogo": False})


def field_arrows(fig: go.Figure, grid: Payload, control: Payload | None) -> None:
    """Draw nonzero vectors and flag the largest matched-control vector changes."""
    x, y, u, v = (np.asarray(grid[k]).ravel() for k in ("x_grid","y_grid","u_grid","v_grid"))
    active = np.hypot(u, v) > 1e-8
    changed = np.zeros_like(active)
    if control and active.any():
        diff = np.hypot(u - np.ravel(control["u_grid"]), v - np.ravel(control["v_grid"]))
        changed = (diff >= np.quantile(diff[active], .85)) & (diff > 1e-7)
    neutral = "#B0C4D8" if st.session_state.get("dark_mode", False) else "#516577"
    for mask, color in ((active & ~changed, neutral), (active & changed, "#F39DA0")):
        if mask.any():
            arrows = ff.create_quiver(x[mask], y[mask], u[mask], v[mask],
                                      scale=max(np.ptp(x), np.ptp(y)) / 28, arrow_scale=.32,
                                      line=dict(color=color, width=1.25))
            fig.add_trace(arrows.data[0])
            fig.data[-1].update(hoverinfo="skip", showlegend=False)


def manifold(data: Payload, window: tuple[float, float], coloring: str, expr: list[float],
             paga: bool, flow: bool, pert: Payload | None) -> go.Figure:
    """Compose masked cells, centroid topology and directional grid vectors."""
    xy = np.asarray(data["umap"])
    time = np.asarray(data["pseudotime"])
    inside = (time >= window[0]) & (time <= window[1])
    fig = go.Figure()
    fig.add_scattergl(x=xy[~inside,0], y=xy[~inside,1], mode="markers", hoverinfo="skip",
                      marker=dict(size=4, color="#E2E8F0", opacity=.18), showlegend=False)
    groups = data["fates"] if coloring == "Lineage fate" else [coloring]
    if coloring == "Lineage fate" and "Unassigned" in data["lineage"]:
        groups = [*groups, "Unassigned"]
    for i, group in enumerate(groups):
        mask = inside.copy()
        marker = dict(size=8, opacity=.92)
        if coloring == "Lineage fate":
            mask &= np.asarray(data["lineage"]) == group
            marker.update(color=[*PALETTE, "#64748B"][i])
        else:
            values = np.asarray({"DPT": time, "Fate entropy": data["entropy"],
                                 "Gene expression": expr}[coloring])
            high = {"DPT": 1, "Fate entropy": 2}.get(coloring, max(values.max(), 1e-8))
            marker.update(color=values[mask], colorscale=RAMP, cmin=0, cmax=high,
                          showscale=True, colorbar=dict(thickness=9, len=.5, title=coloring))
        fig.add_scattergl(x=xy[mask,0], y=xy[mask,1], mode="markers", marker=marker,
                          text=np.asarray(data["cell_type"])[mask], customdata=time[mask],
                          hovertemplate="%{text}<br>DPT %{customdata:.3f}<extra></extra>",
                          name=group.replace("_Lineage",""), showlegend=coloring=="Lineage fate")
    if paga:
        graph = data["paga_graph"]
        centers = np.asarray(graph["centroids"])
        weights = np.asarray(graph["connectivities"])
        for i,j in zip(*np.nonzero(np.triu(weights, 1))):
            pts = centers[[i,j]]
            fig.add_scatter(x=pts[:,0], y=pts[:,1], mode="lines", hoverinfo="skip",
                            line=dict(width=.5+3*weights[i,j], color="#64748B"),
                            opacity=.6, showlegend=False)
        for (x,y), label in zip(centers, graph["cell_types"]):
            fig.add_annotation(x=x,y=y,text=label,showarrow=False,bgcolor="#F8FAFC",
                               bordercolor="white",borderwidth=2,font_size=10)
    if flow:
        grid = pert["streamline_grid"] if pert else data["control_grid"]
        field_arrows(fig, grid, pert and pert["control_grid"])
    fig.update_xaxes(title="UMAP 1", showgrid=False, zeroline=False)
    fig.update_yaxes(title="UMAP 2", showgrid=False, zeroline=False, scaleanchor="x")
    return style(fig, 530)


def trends(selected: list[str], source: str, dataset: str) -> go.Figure:
    """Plot cubic lineage trajectories and pointwise confidence bands."""
    fig = go.Figure()
    for n, gene in enumerate(selected):
        colors = dict(zip(("Erythroid_Lineage","Myeloid_Lineage","Lymphoid_Lineage"), PALETTE[1:]))
        for branch, curve in fetch(source,dataset,"gene_trend",gene)["curves"].items():
            color = colors[branch]
            x = curve["time"]
            name = gene + " · " + branch.split("_")[0]
            fig.add_scatter(x=x+x[::-1], y=curve["upper"]+curve["lower"][::-1],
                            fill="toself", fillcolor=color, opacity=.18, mode="lines",
                            line_width=0, hoverinfo="skip", legendgroup=name, showlegend=False)
            fig.add_scatter(x=x,y=curve["mean"],mode="lines",name=name,legendgroup=name,
                            line=dict(color=color,width=2,dash=["solid","dash","dot","dashdot"][n%4]))
    fig.update_xaxes(title="DPT", range=[0,1])
    fig.update_yaxes(title="Log-normalized expression")
    return style(fig, 365)


def uploaded_dataset() -> str | None:
    """Process a file on demand and keep only the current upload in session state."""
    from app.uploads import MAX_UPLOAD_MB, process_upload
    with st.sidebar.form("upload_dataset"):
        upload = st.file_uploader("上传 AnnData", type=["h5ad"],
                                  help=f"上限 {MAX_UPLOAD_MB} MB。需包含原始计数、cell_type，以及 HSC / CD34 或根细胞索引。")
        run = st.form_submit_button("处理数据")
    if run and upload is None:
        st.sidebar.warning("请先选择一个 .h5ad 文件。")
    if run and upload is not None:
        st.session_state.pop("uploaded_cohort", None)
        st.session_state.pop("upload_id", None)
        st.session_state.pop("uploaded_perturbation", None)
        try:
            with st.spinner("正在计算上传数据的轨迹和速度场…"):
                contents = upload.getvalue()
                cohort = process_upload(contents)
                st.session_state["uploaded_cohort"] = cohort
                st.session_state["upload_id"] = sha256(contents).hexdigest()
        except ValueError as error:
            st.sidebar.error(str(error))
        except Exception:
            logging.exception("Uploaded cohort analysis failed")
            st.sidebar.error("无法完成轨迹分析。请检查文件格式、细胞注释和原始计数。")
    if "uploaded_cohort" in st.session_state:
        if st.sidebar.button("清除上传结果"):
            st.session_state.pop("uploaded_cohort", None)
            st.session_state.pop("upload_id", None)
            st.session_state.pop("uploaded_perturbation", None)
            st.rerun()
        st.sidebar.caption(st.session_state["uploaded_cohort"].model_note)
        return st.session_state["upload_id"]
    with st.container(border=True):
        st.subheader("分析自己的 AnnData 数据")
        st.write("在左侧选择一个 .h5ad 文件，然后点击「处理数据」。")
        st.caption("文件上限 64 MB。请提供原始计数、细胞类型，以及 HSC / CD34 或根细胞索引。")
    return None


def main() -> None:
    """Render the dashboard and route controls to the selected dataset."""
    st.set_page_config(page_title="CellDynamics Flow", layout="wide", initial_sidebar_state="auto")
    css = (ROOT/"app/assets/clean_lab.css").read_text(encoding="utf-8")
    side = st.sidebar
    dark_mode = side.toggle("深色模式", key="dark_mode")
    theme_marker = '<span id="lab-dark-mode" hidden></span>' if dark_mode else ""
    st.markdown(f"<style>{css}</style>{theme_marker}", unsafe_allow_html=True)
    side.header("Trajectory controls")
    st.title("CellDynamics Flow")
    labels = {"train":"Train","test":"Cross-Batch Test","upload":"上传自己的数据"}
    dataset = side.selectbox("Dataset", list(labels), format_func=labels.__getitem__)
    if dataset == "upload":
        source = "Upload"
        dataset = uploaded_dataset()
        if dataset is None:
            return
    else:
        local = (ROOT/f"data/processed/hema_{dataset}.h5ad").is_file()
        source = side.radio("Data source", ["Local","API"], horizontal=True,
                            index=0 if local and not os.getenv("CELLFLOW_API_URL") else 1)
    try:
        data = fetch(source,dataset,"overview")
    except (OSError, URLError) as error:
        st.error(f"Could not load {dataset} from {source}. Check the selected data source.")
        st.caption(str(error))
        return
    genes = list(dict.fromkeys([g for g in PRIORITY if g in data["genes"]] + data["genes"]))
    color_options = ["DPT","Lineage fate","Gene expression"]
    if data["entropy"] is not None:
        color_options.insert(2, "Fate entropy")
    coloring = side.selectbox("Cell color", color_options)
    expr = []
    if coloring == "Gene expression":
        marker = side.selectbox("Expression gene", genes)
        expr = fetch(source,dataset,"gene_trend",marker)["expression"]
    flow = side.checkbox("Velocity field", True)
    paga = side.checkbox("PAGA topology", True)
    side.divider()
    side.header("In-silico perturbation")
    model_genes = set(data.get("model_genes", genes))
    pert = None
    if model_genes:
        gene = side.selectbox("Target gene", [g for g in genes if g in model_genes])
        modes = {"Wildtype 野生型对照":"","Knockout 虚拟基因敲除 (0x)":"knockout",
                 "Overexpression 虚拟过表达 (3x)":"overexpress"}
        mode = modes[side.radio("Perturbation mode",list(modes))]
        pert = fetch(source,dataset,"perturb",gene,mode) if mode else None
    else:
        side.caption("当前数据无法运行基因扰动。")
    cards = [("Total cells",f"{len(data['umap']):,}"),
             ("Pseudotime · Spearman ρ",f"{data['spearman']:.3f}" if data['spearman'] is not None else "—"),
             ("Stem / progenitor · F1", f"{data['stem_f1']:.3f}" if data["stem_f1"] is not None else "—"),
             ("Top driver TF",data["top_tf"] or "—")]
    for col,(label,value) in zip(st.columns(4), cards):
        col.markdown(f'<div class="clean-card"><span>{label}</span><strong translate="no">{value}</strong></div>',
                     unsafe_allow_html=True)
    with st.container(border=True):
        window = st.slider("Developmental Pseudotime Window (t)",0.0,1.0,(0.0,1.0),step=0.02)
    left,right = st.columns([.55,.45])
    with left.container(border=True):
        st.subheader("Hematopoietic trajectory")
        chart(manifold(data,window,coloring,expr,paga,flow,pert), "trajectory", dataset)
        count = np.count_nonzero((np.asarray(data["pseudotime"])>=window[0]) &
                                 (np.asarray(data["pseudotime"])<=window[1]))
        flow_note = ""
        if flow:
            flow_note = (" · Coral arrows mark the largest changes from the matched control."
                         if pert else " · " + ("Wildtype model flow" if data["entropy"] is not None else "DPT flow"))
        st.caption(f"{count:,} cells in window{flow_note}")
    with right.container(border=True):
        st.subheader("Branch-specific transcription")
        defaults = [g for g in ("GATA1","SPI1","CD34") if g in genes] or genes[:1]
        selected = st.multiselect("Trend genes",genes,default=defaults)
        trend = trends(selected,source,dataset)
        if trend.data:
            chart(trend, "trends", dataset)
            st.caption("Shared stem cells enter each branch fit. Shading shows pointwise 95% confidence intervals.")
        elif not selected:
            st.info("Select genes to display their branch trends.")
        else:
            st.info("Branch curves need annotated lineage cells at enough pseudotime points.")
    if data["entropy"] is None:
        return
    with right.container(border=True):
        st.subheader("Fate shift & gene attention")
        a,b = st.columns(2)
        delta = 100*np.asarray(pert["delta"] if pert else np.zeros(4))
        bound = max(np.max(np.abs(delta))*1.12,.001)
        butterfly = go.Figure(go.Bar(x=delta,y=["Stem","Erythroid","Myeloid","Lymphoid"],
                                      orientation="h",marker_color=PALETTE))
        butterfly.update_xaxes(title="Fate shift (percentage points)",range=[-bound,bound],zeroline=True)
        with a:
            chart(style(butterfly,260), "fate_shift", dataset)
        ranking = go.Figure(go.Bar(y=data["drivers"][::-1],x=data["weights"][::-1],
                                   orientation="h",marker_color="#95BCE5"))
        ranking.update_xaxes(title="Mean gate weight")
        with b:
            chart(style(ranking,300), "gene_attention", dataset)
        st.caption("Shift in stem/progenitor cells · Top 12 genes by mean attention")


if __name__ == "__main__":
    main()
