"""
Tab 4 – Topic model: compute, manage, and explore topic models.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from src.computation import cancel_job, clear_job, get_job_status, start_job
from src.embeddings.manager import EmbeddingManager
from src.project.manager import ProjectManager
from src.topics.manager import TopicManager
from src.visualization.manager import VizManager

_AMI_HELP = (
    "**AMI (Adjusted Mutual Information)** — measures how much information two "
    "clusterings share, corrected for chance. "
    "Range: 0–1 (slightly negative values are possible). "
    "0 = no better than random; 1 = perfect agreement. "
    "Typical good values: > 0.5."
)
_ARI_HELP = (
    "**ARI (Adjusted Rand Index)** — fraction of document pairs assigned "
    "consistently across two clusterings, corrected for chance. "
    "Range: −1 to 1. "
    "0 = random agreement; 1 = perfect agreement. "
    "Typical good values: > 0.5."
)


def render():

    project_id = st.session_state.get("active_project_id")
    if not project_id:
        st.info("Select a project in the **Projects** tab first.")
        return

    # Tabs first — fixed position in the component tree so selection is preserved
    tab_models, tab_rob, tab_cmp = st.tabs(["Topic models", "Robustness", "Comparison"])

    with tab_models:
        _render_job_progress(project_id, [("topic_job_id", "topic model")])
        _render_topic_models_tab(project_id)

    with tab_rob:
        _render_job_progress(project_id, [("rob_job_id", "robustness")])
        _render_robustness(project_id)

    with tab_cmp:
        _render_compare(project_id)


def _render_topic_models_tab(project_id: str):
    topics = TopicManager.list_topics(project_id)

    if "exp_new_topic" not in st.session_state:
        st.session_state["exp_new_topic"] = len(topics) == 0
    if st.session_state.get("_new_topic_active"):
        st.session_state["exp_new_topic"] = True
    with st.expander("New topic model", expanded=st.session_state["exp_new_topic"]):
        _render_new(project_id)

    with st.expander("Manage topic models", expanded=False):
        _render_manage(project_id)

    if not topics:
        return

    st.divider()

    # ── Quality table ──────────────────────────────────────────────────────────
    _render_quality_table(project_id, topics)

    st.divider()

    # ── Topic model selector ───────────────────────────────────────────────────
    st.header("Inspect topics")
    topic_options = {f"{t['name']} ({t.get('n_clusters', '?')} clusters)": t["id"] for t in topics}
    pending = st.session_state.pop("_pending_topic_label", None)
    if pending:
        match = next((k for k in topic_options if k.startswith(pending + " (")), None)
        if match:
            st.session_state["topic_sel"] = match
    selected_label = st.selectbox("Topic model", list(topic_options.keys()), key="topic_sel")
    topic_id = topic_options[selected_label]

    # Load shared data once
    df_data = ProjectManager.load_data(project_id)
    project_meta = ProjectManager.get_project(project_id)
    text_cols = project_meta.get("text_cols", [])
    labels_df = TopicManager.load_labels(project_id, topic_id)
    cluster_info = {}
    try:
        cluster_info = TopicManager.load_cluster_info(project_id, topic_id)
    except Exception:
        pass

    # ── 1. Visualization ───────────────────────────────────────────────────────
    _render_topic_viz(project_id, labels_df, cluster_info, df_data, text_cols)

    st.divider()

    # ── 2. Topic summary table ─────────────────────────────────────────────────
    _render_topic_table(cluster_info, df_data, text_cols)

    st.divider()

    # ── 3. Documents in selected topic ─────────────────────────────────────────
    _render_topic_docs(cluster_info, labels_df, df_data, text_cols)


# ── Progress ────────────────────────────────────────────────────────────────────

def _render_job_progress(project_id: str, job_keys=None):
    if job_keys is None:
        job_keys = [("topic_job_id", "topic model"), ("rob_job_id", "robustness")]
    for key, label in job_keys:
        job_id = st.session_state.get(key)
        if not job_id:
            continue
        status = get_job_status(st.session_state, job_id)
        if not status["done"]:
            st.info(status.get("progress_msg", f"Computing {label}…"))
            st.progress(status.get("progress", 0.0))
            if st.button("Cancel", key=f"{key}_cancel"):
                cancel_job(st.session_state, job_id)
            time.sleep(0.3)
            st.rerun()
        else:
            if status.get("error"):
                st.error(f"Error: {status['error']}")
            else:
                st.success(f"{label.capitalize()} computed!")
            clear_job(st.session_state, job_id)
            st.session_state.pop(key, None)
            if key == "topic_job_id":
                st.session_state.pop("_new_topic_active", None)


# ── Quality table ────────────────────────────────────────────────────────────────

def _fmt_metric(val) -> str:
    try:
        f = float(val)
        return f"{f:.4f}" if not np.isnan(f) else "—"
    except (TypeError, ValueError):
        return "—"


def _render_quality_table(project_id: str, topics: list):
    cache_key = f"_topic_quality_{project_id}"
    quality_cache = st.session_state.get(cache_key, {})

    # Seed cache from disk for any topics not yet loaded this session
    updated = False
    for t in topics:
        if t["id"] not in quality_cache:
            saved = TopicManager.load_quality(project_id, t["id"])
            if saved is not None:
                quality_cache[t["id"]] = saved
                updated = True
    if updated:
        st.session_state[cache_key] = quality_cache

    # Handle running quality job
    qual_job = st.session_state.get("quality_job_id")
    if qual_job:
        status = get_job_status(st.session_state, qual_job)
        if not status["done"]:
            st.info(status.get("progress_msg", "Computing quality metrics…"))
            st.progress(status.get("progress", 0.0))
            time.sleep(0.3)
            st.rerun()
        else:
            if status.get("error"):
                st.warning(f"Quality computation error: {status['error'][:300]}")
            elif status.get("result"):
                quality_cache.update(status["result"])
                st.session_state[cache_key] = quality_cache
            clear_job(st.session_state, qual_job)
            st.session_state.pop("quality_job_id", None)

    st.subheader("Topic model quality")

    rows = []
    for t in topics:
        q = quality_cache.get(t["id"], {})
        rows.append({
            "Name": t["name"],
            "Method": t["method"],
            "Clusters": t.get("n_clusters", "?"),
            "C_v": _fmt_metric(q.get("cv")),
            "NPMI": _fmt_metric(q.get("npmi")),
            "Diversity": _fmt_metric(q.get("diversity")),
        })
    st.dataframe(
        pd.DataFrame(rows).set_index("Name"),
        column_config={
            "C_v": st.column_config.TextColumn(
                "C_v",
                help=(
                    "**C_v coherence** — measures semantic similarity of a topic's top words "
                    "using sliding-window NPMI and cosine similarity over word co-occurrence vectors. "
                    "Range: ~0–1. Higher is better. Typical good values: 0.5–0.7."
                ),
            ),
            "NPMI": st.column_config.TextColumn(
                "NPMI",
                help=(
                    "**NPMI coherence** — average Normalized Pointwise Mutual Information over "
                    "all pairs of top words within each topic. "
                    "Range: −1 to 1 (0 = independent). Higher is better. "
                    "Typical good values: 0.1–0.3."
                ),
            ),
            "Diversity": st.column_config.TextColumn(
                "Diversity",
                help=(
                    "**Topic diversity** — fraction of unique words across all topics' top-word lists. "
                    "Range: 0–1. Higher means topics share fewer words (less redundancy). "
                    "Values above 0.7 indicate good coverage of distinct themes."
                ),
            ),
        },
        width="stretch",
    )

    uncomputed = [t["id"] for t in topics if t["id"] not in quality_cache]
    if uncomputed:
        if st.button("Compute quality metrics", key="quality_compute_btn"):
            from src.topics.quality import compute_project_quality
            job_id = start_job(
                st.session_state,
                compute_project_quality,
                project_id,
                uncomputed,
                label="Computing topic quality metrics…",
            )
            st.session_state["quality_job_id"] = job_id
            st.rerun()


# ── New topic model ──────────────────────────────────────────────────────────────

def _render_new(project_id: str):
    saved_type = st.session_state.get("_topic_type_saved")
    if saved_type and "topic_type" not in st.session_state:
        st.session_state["topic_type"] = saved_type
    topic_type = st.selectbox(
        "Type", ["BERTopic-like", "LDA"], key="topic_type",
        on_change=lambda: st.session_state.update({"_new_topic_active": True}),
    )
    st.session_state["_topic_type_saved"] = topic_type
    if topic_type == "LDA":
        _render_lda_form(project_id)
    else:
        _render_clustering_form(project_id)


def _render_clustering_form(project_id: str):
    embeddings = EmbeddingManager.list_embeddings(project_id)
    if not embeddings:
        st.warning("No embeddings. Compute one in the Embeddings tab first.")
        return

    # ── Main choices ──────────────────────────────────────────────────────────
    emb_options = {e["name"]: e["id"] for e in embeddings}
    sel_emb = st.selectbox("Embedding", list(emb_options.keys()), key="cl_emb")
    emb_id = emb_options[sel_emb]

    c1, c2 = st.columns(2)
    with c1:
        dim_method = st.selectbox(
            "Pre-reduction", ["UMAP", "t-SNE", "PCA"], key="cl_dim_method",
            help="Dimensionality reduction applied to the embedding before clustering. "
                 "UMAP preserves local and global structure and supports robustness evaluation. "
                 "t-SNE is slower and does not support out-of-sample projection (no cross-validation). "
                 "PCA is fast and deterministic but captures only linear structure.",
        )
    with c2:
        method = st.selectbox(
            "Clustering", ["HDBScan", "K-Medoids", "Hierarchical"], key="topic_method",
            help="Clustering algorithm applied after pre-reduction. "
                 "HDBScan automatically finds the number of clusters and marks outliers as noise (cluster −1). "
                 "K-Medoids and Hierarchical require specifying the number of clusters.",
        )

    # ── Detailed parameters ───────────────────────────────────────────────────
    st.markdown(f"**{dim_method} parameters**")
    dim_params = {"dim_method": dim_method}
    if dim_method == "UMAP":
        p1, p2, p3, p4 = st.columns(4)
        dim_params["n_components"] = p1.number_input(
            "Components", 2, 50, 5, key="cl_dim_nc",
            help="Dimensionality of the UMAP-reduced space fed to the clusterer. "
                 "Lower values (5–15) work well for clustering; higher values preserve more detail.",
        )
        dim_params["n_neighbors"] = p2.number_input(
            "n_neighbors", 2, 200, 15, key="cl_dim_nn",
            help="Size of the local neighbourhood UMAP uses to learn the manifold. "
                 "Small values → focus on local structure. Large values → more global structure.",
        )
        dim_params["min_dist"] = p3.number_input(
            "min_dist", 0.0, 0.5, 0.0, key="cl_dim_md",
            help="Minimum distance between points in the reduced space. "
                 "0.0 packs points tightly into clusters, which is usually best for clustering.",
        )
        dim_params["metric"] = p4.selectbox(
            "Metric", ["cosine", "euclidean"], key="cl_dim_metric",
            help="Distance metric in the original embedding space. "
                 "Cosine is recommended for sentence-transformer and TF-IDF embeddings. "
                 "Euclidean can work better for count-based or fastText embeddings.",
        )
    elif dim_method == "t-SNE":
        p1, p2, p3, p4 = st.columns(4)
        dim_params["n_components"] = p1.number_input(
            "Components", 2, 3, 2, key="cl_dim_nc",
            help="2 or 3 output dimensions.",
        )
        dim_params["perplexity"] = p2.number_input(
            "Perplexity", 5, 500, 30, key="cl_dim_perp",
            help="Balances attention to local vs. global structure. "
                 "Roughly the number of close neighbours each point considers. "
                 "Typical range: 5–50 for small corpora, up to 500 for large ones.",
        )
        dim_params["max_iter"] = p3.number_input(
            "Iterations", 250, 5000, 1000, key="cl_dim_iter",
            help="Number of optimisation iterations. More iterations → more stable layout.",
        )
        dim_params["metric"] = p4.selectbox(
            "Metric", ["cosine", "euclidean"], key="cl_dim_metric",
            help="Distance metric in the original embedding space.",
        )
        st.caption("t-SNE does not support robustness evaluation.")
    elif dim_method == "PCA":
        p1, _ = st.columns([1, 3])
        dim_params["n_components"] = p1.number_input(
            "Components", 2, 200, 10, key="cl_dim_nc",
            help="Number of principal components kept before clustering. "
                 "Captures the top linear directions of variance in the embedding.",
        )

    st.markdown(f"**{method} parameters**")
    cluster_params = {}
    if method == "HDBScan":
        p1, p2 = st.columns(2)
        cluster_params["min_cluster_size"] = p1.number_input(
            "min_cluster_size", 2, 1000, 10, key="cl_hdb_mcs",
            help="Minimum number of documents required to form a cluster. "
                 "Smaller values → more, smaller clusters. Larger values → fewer, larger clusters. "
                 "Documents that don't fit any cluster are labelled as noise (−1).",
        )
        cluster_params["min_samples"] = p2.number_input(
            "min_samples", 1, 500, 5, key="cl_hdb_ms",
            help="Controls how conservative the clustering is. "
                 "Higher values → denser core regions required → more noise points. "
                 "Setting it equal to min_cluster_size is a common default.",
        )
        cluster_params["metric"] = "euclidean"
    elif method == "K-Medoids":
        p1, p2, p3 = st.columns(3)
        cluster_params["n_clusters"] = p1.number_input(
            "n_clusters", 2, 500, 10, key="cl_km_k",
            help="Number of clusters to produce. Every document is assigned to exactly one cluster.",
        )
        cluster_params["metric"] = p2.selectbox(
            "Metric", ["euclidean", "cosine"], key="cl_km_metric",
            help="Distance metric used to assign documents to medoids.",
        )
        cluster_params["method"] = p3.selectbox(
            "Method", ["pam", "alternate"], key="cl_km_method",
            help="Optimisation strategy. "
                 "PAM (Partitioning Around Medoids) is exact but slower. "
                 "Alternate is a faster approximation suitable for large corpora.",
        )
    elif method == "Hierarchical":
        p1, p2 = st.columns(2)
        cluster_params["n_clusters"] = p1.number_input(
            "n_clusters", 2, 500, 10, key="cl_hier_k",
            help="Number of clusters to cut from the dendrogram.",
        )
        cluster_params["linkage"] = p2.selectbox(
            "Linkage", ["ward", "complete", "average", "single"], key="cl_hier_link",
            help="Criterion for merging clusters. "
                 "Ward minimises within-cluster variance (recommended for compact clusters). "
                 "Complete uses the maximum pairwise distance. "
                 "Average uses the mean pairwise distance. "
                 "Single uses the minimum pairwise distance (tends to chain).",
        )
        cluster_params["metric"] = "euclidean"

    emb_name = sel_emb
    default_name = f"{method} {dim_method} {emb_name}"
    if st.session_state.get("_cl_name_combo") != (method, dim_method, emb_id):
        st.session_state["cl_name"] = default_name
        st.session_state["_cl_name_combo"] = (method, dim_method, emb_id)
    name = st.text_input("Result name", value=default_name, key="cl_name")

    if st.button("Run clustering", type="primary", key="cl_run"):
        if not name.strip():
            st.error("Please enter a name.")
            return
        job_id = start_job(
            st.session_state,
            TopicManager.compute_clustering,
            project_id,
            emb_id,
            name.strip(),
            method,
            dim_params,
            cluster_params,
            label=f"Running {method}…",
        )
        st.session_state["topic_job_id"] = job_id
        st.session_state["_pending_topic_label"] = name.strip()
        st.rerun()


def _render_lda_form(project_id: str):
    n_topics = st.number_input(
        "Number of topics", 2, 500, 10, key="lda_k",
        help="Number of latent topics to discover. "
             "Start with a round number (10–20) and compare quality metrics to tune.",
    )
    keep_n = st.number_input(
        "Vocabulary size", 100, 100_000, 10_000, key="lda_keepn",
        help="Maximum number of terms kept after frequency filtering. "
             "Reducing this speeds up training and removes rare, noisy words.",
    )
    no_below = st.number_input(
        "Min doc frequency", 1, 100, 2, key="lda_mindf",
        help="Terms appearing in fewer than this many documents are removed. "
             "Filters out very rare words that add noise without contributing to topics.",
    )
    no_above = st.slider(
        "Max document frequency (%)", 1, 100, 95, key="lda_maxdf",
        help="Terms appearing in more than this fraction of documents are removed. "
             "Acts as a stop-word filter for corpus-specific common words.",
    ) / 100
    col_p, col_i = st.columns(2)
    with col_p:
        passes = st.number_input("Passes", 1, 500, 10, key="lda_passes",
                                 help="Full passes over the corpus during training.")
    with col_i:
        iterations = st.number_input("Iterations", 1, 1000, 100, key="lda_iter",
                                     help="E-step iterations per document per pass.")

    col_a1, col_a2 = st.columns(2)
    with col_a1:
        alpha_mode = st.selectbox("Alpha", ["asymmetric", "symmetric", "auto", "custom"],
                                  key="lda_alpha_mode",
                                  help="Dirichlet prior on the per-document topic distribution. "
                                       "asymmetric: each topic gets a different learned weight (recommended). "
                                       "symmetric: uniform prior, same weight for all topics. "
                                       "auto: fully learned from data. "
                                       "custom: set a single scalar value manually.")
    with col_a2:
        if alpha_mode == "custom":
            st.number_input("Alpha value", 0.001, 10.0, 0.1, key="lda_alpha_val")

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        beta_mode = st.selectbox("Beta", ["auto", "symmetric", "custom"],
                                 key="lda_beta_mode",
                                 help="Dirichlet prior on the per-topic word distribution. "
                                      "auto: learned from data (recommended). "
                                      "symmetric: uniform prior across all words. "
                                      "custom: set a single scalar value manually.")
    with col_b2:
        if beta_mode == "custom":
            st.number_input("Beta value", 0.001, 10.0, 0.1, key="lda_beta_val")

    name = st.text_input("Result name", value="LDA", key="lda_name")

    if st.button("Run LDA", type="primary", key="lda_run"):
        if not name.strip():
            st.error("Please enter a name.")
            return
        alpha_mode = st.session_state["lda_alpha_mode"]
        alpha_val = float(st.session_state.get("lda_alpha_val", 0.1)) if alpha_mode == "custom" else alpha_mode
        beta_mode = st.session_state["lda_beta_mode"]
        eta_val = float(st.session_state.get("lda_beta_val", 0.1)) if beta_mode == "custom" else beta_mode
        lda_params = {
            "n_topics": int(n_topics),
            "keep_n": int(keep_n),
            "no_below": int(no_below),
            "no_above": float(no_above),
            "passes": int(passes),
            "iterations": int(iterations),
            "alpha": alpha_val,
            "eta": eta_val,
        }
        job_id = start_job(
            st.session_state,
            TopicManager.compute_lda,
            project_id,
            name.strip(),
            lda_params,
            label="Fitting LDA…",
        )
        st.session_state["topic_job_id"] = job_id
        st.session_state["_pending_topic_label"] = name.strip()
        st.rerun()


# ── Manage ───────────────────────────────────────────────────────────────────────

def _render_manage(project_id: str):
    topics = TopicManager.list_topics(project_id)
    if not topics:
        st.caption("No topic models yet.")
        return

    for t in topics:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
            with c1:
                noise_str = f" | noise: {t['n_noise']}" if t.get("n_noise") else ""
                st.markdown(f"**{t['name']}** — {t['method']} — {t.get('n_clusters', '?')} clusters{noise_str}")
                st.caption(t.get("created_at", "")[:10])
            with c2:
                if st.button("Params", key=f"top_params_{t['id']}"):
                    k = f"top_show_params_{t['id']}"
                    st.session_state[k] = not st.session_state.get(k, False)
            with c3:
                if st.button("Rename", key=f"top_ren_{t['id']}"):
                    st.session_state[f"top_rename_{t['id']}"] = True
            with c4:
                if st.button("Delete", key=f"top_del_{t['id']}"):
                    st.session_state[f"top_del_confirm_{t['id']}"] = True

            if st.session_state.get(f"top_show_params_{t['id']}"):
                if t.get("kind") == "lda":
                    st.json(t.get("lda_params", {}), expanded=True)
                else:
                    st.json({
                        "pre_reduction": t.get("dim_params", {}),
                        "clustering": t.get("cluster_params", {}),
                    }, expanded=True)

            if st.session_state.get(f"top_rename_{t['id']}"):
                new = st.text_input("New name", value=t["name"], key=f"top_ren_val_{t['id']}")
                r1, r2 = st.columns(2)
                with r1:
                    if st.button("Save", key=f"top_ren_save_{t['id']}"):
                        TopicManager.rename(project_id, t["id"], new)
                        st.session_state.pop(f"top_rename_{t['id']}", None)
                        st.rerun()
                with r2:
                    if st.button("Cancel", key=f"top_ren_cancel_{t['id']}"):
                        st.session_state.pop(f"top_rename_{t['id']}", None)
                        st.rerun()

            if st.session_state.get(f"top_del_confirm_{t['id']}"):
                st.warning("Delete this topic model and all its robustness results?")
                d1, d2 = st.columns(2)
                with d1:
                    if st.button("Yes", key=f"top_del_yes_{t['id']}"):
                        TopicManager.delete(project_id, t["id"])
                        st.session_state.pop(f"top_del_confirm_{t['id']}", None)
                        st.rerun()
                with d2:
                    if st.button("No", key=f"top_del_no_{t['id']}"):
                        st.session_state.pop(f"top_del_confirm_{t['id']}", None)
                        st.rerun()


# ── 1. Visualization ─────────────────────────────────────────────────────────────

def _render_topic_viz(
    project_id: str,
    labels_df: pd.DataFrame,
    cluster_info: dict,
    df_data: pd.DataFrame,
    text_cols: list,
):
    import plotly.express as px
    from src.config import PLOT_POINT_SIZE, PLOT_OPACITY
    from src.project.data import concat_text_columns

    vizs = VizManager.list_vizs(project_id)
    if not vizs:
        st.caption("No visualizations yet — compute one in the Visualization tab.")
        return

    st.subheader("Visualization")
    viz_options = {v["name"]: v["id"] for v in vizs}
    sel_viz = st.selectbox("Visualization", list(viz_options.keys()), key="topic_viz_sel")
    viz_id = viz_options[sel_viz]

    coords_df = VizManager.load_coords(project_id, viz_id)
    coords_df = coords_df.merge(labels_df, on="doc_idx", how="left")
    coords_df["cluster_id"] = coords_df["cluster_id"].fillna(-1).astype(int)

    def _topic_label(cid: int) -> str:
        if cid == -1:
            return "Noise"
        info = cluster_info.get(str(cid), {})
        terms = ", ".join(t for t, _ in info.get("top_terms", [])[:5])
        return f"Topic {cid}: {terms}" if terms else f"Topic {cid}"

    coords_df["topic"] = coords_df["cluster_id"].map(_topic_label)
    coords_df["cluster_id"] = coords_df["cluster_id"].astype(str)
    sorted_cluster_ids = sorted(coords_df["cluster_id"].unique(), key=lambda v: int(v))

    fig = px.scatter(
        coords_df, x="x", y="y",
        color="cluster_id",
        category_orders={"cluster_id": sorted_cluster_ids},
        hover_data={"x": False, "y": False, "doc_id": True, "cluster_id": False, "topic": True},
        custom_data=["doc_idx", "doc_id", "topic"],
        opacity=PLOT_OPACITY,
    )
    fig.update_traces(
        marker=dict(size=PLOT_POINT_SIZE),
        selected=dict(marker=dict(color="red", size=PLOT_POINT_SIZE * 3)),
        unselected=dict(marker=dict(opacity=PLOT_OPACITY)),
    )
    fig.update_layout(
        height=600,
        uirevision="constant",
        xaxis=dict(showticklabels=False, title=""),
        yaxis=dict(showticklabels=False, title="", scaleanchor="x", scaleratio=1),
        legend_title_text="Topic",
    )

    plot_col, detail_col = st.columns([3, 1])

    with plot_col:
        event = st.plotly_chart(fig, width="stretch", on_select="rerun", key="topic_scatter")

    with detail_col:
        st.markdown("**Document**")
        selected_points = event.get("selection", {}).get("points", []) if event else []
        if selected_points:
            pt = selected_points[0]
            customdata = pt.get("customdata", [])
            doc_idx = int(customdata[0]) if len(customdata) > 0 else None
            doc_id = str(customdata[1]) if len(customdata) > 1 else None
            topic = str(customdata[2]) if len(customdata) > 2 else ""
            if doc_idx is not None:
                st.markdown(f"**ID:** {doc_id or doc_idx}")
                st.markdown(f"**{topic}**")
                st.divider()
                if text_cols:
                    full_text = concat_text_columns(df_data.iloc[[doc_idx]], text_cols).iloc[0]
                    st.text(full_text)
            if len(selected_points) > 1:
                st.caption(f"+{len(selected_points) - 1} more selected")
        else:
            st.caption("Click a point to inspect it.")


# ── 2. Topic summary table ───────────────────────────────────────────────────────

def _render_topic_table(cluster_info: dict, df_data: pd.DataFrame, text_cols: list):
    from src.project.data import concat_text_columns

    if not cluster_info:
        return

    st.subheader("Topics")

    texts_series = concat_text_columns(df_data, text_cols) if text_cols else None
    rows = []
    for cid_str, info in sorted(cluster_info.items(), key=lambda x: int(x[0])):
        cid = int(cid_str)
        label = "Noise" if cid == -1 else f"Topic {cid}"
        top_words = ", ".join(t for t, _ in info.get("top_terms", [])[:10])
        rep_text = ""
        if texts_series is not None:
            for doc_idx in info.get("top_doc_indices", [])[:1]:
                try:
                    rep_text = str(texts_series.iloc[doc_idx])[:200]
                except Exception:
                    pass
        rows.append({
            "Topic": label,
            "N docs": info.get("n_docs", "?"),
            "Representative words": top_words,
            "Representative text": rep_text,
        })

    st.dataframe(pd.DataFrame(rows).set_index("Topic"), width="stretch")


# ── 3. Documents in selected topic ───────────────────────────────────────────────

def _render_topic_docs(
    cluster_info: dict,
    labels_df: pd.DataFrame,
    df_data: pd.DataFrame,
    text_cols: list,
):
    from src.project.data import concat_text_columns

    if not cluster_info:
        return

    st.subheader("Documents in topic")

    topic_labels = {}
    for cid_str, info in sorted(cluster_info.items(), key=lambda x: int(x[0])):
        cid = int(cid_str)
        label = "Noise" if cid == -1 else f"Topic {cid}"
        terms = ", ".join(t for t, _ in info.get("top_terms", [])[:5])
        display = f"{label}: {terms}" if terms else label
        topic_labels[display] = cid

    sel_display = st.selectbox("Topic", list(topic_labels.keys()), key="topic_docs_sel")
    sel_cid = topic_labels[sel_display]

    doc_indices = labels_df.loc[labels_df["cluster_id"] == sel_cid, "doc_idx"].tolist()
    if not doc_indices:
        st.caption("No documents.")
        return

    subset = df_data.iloc[doc_indices].copy()
    if text_cols:
        subset = subset.reset_index(drop=True)
        subset.insert(0, "text", concat_text_columns(subset, text_cols))
    st.caption(f"{len(subset):,} documents")
    st.dataframe(subset, width="stretch")


# ── Robustness ───────────────────────────────────────────────────────────────────

def _is_nondeterministic(topic_meta: dict) -> bool:
    """True for methods that produce different results across runs."""
    if topic_meta.get("kind") == "lda":
        return True
    dim_method = topic_meta.get("dim_params", {}).get("dim_method", "UMAP")
    return dim_method in ("UMAP", "t-SNE")


def _robustness_table(rob_results: list):
    """Render a unified results table for CV and multi-run robustness records."""
    rows = []
    for r in sorted(rob_results, key=lambda x: x.get("created_at", ""), reverse=True):
        rtype = r.get("type", "cv")
        if rtype == "multi_run":
            ami_vals = [p["ami"] for p in r.get("pairs", []) if not np.isnan(p.get("ami", float("nan")))]
            ari_vals = [p["ari"] for p in r.get("pairs", []) if not np.isnan(p.get("ari", float("nan")))]
            n_label = r.get("n_runs", "?")
            type_label = "Multi-run"
        else:
            ami_vals = [f["ami_test"] for f in r.get("folds", []) if not np.isnan(f.get("ami_test", float("nan")))]
            ari_vals = [f["ari_test"] for f in r.get("folds", []) if not np.isnan(f.get("ari_test", float("nan")))]
            n_label = r.get("n_splits", "?")
            type_label = "CV"
        rows.append({
            "Timestamp": r.get("created_at", "")[:19].replace("T", " "),
            "Type": type_label,
            "N": n_label,
            "Median AMI": round(float(np.median(ami_vals)), 4) if ami_vals else float("nan"),
            "Median ARI": round(float(np.median(ari_vals)), 4) if ari_vals else float("nan"),
            "AMI range": f"{min(ami_vals):.3f} – {max(ami_vals):.3f}" if ami_vals else "—",
            "ARI range": f"{min(ari_vals):.3f} – {max(ari_vals):.3f}" if ari_vals else "—",
        })
    st.dataframe(
        pd.DataFrame(rows).set_index("Timestamp"),
        column_config={
            "Median AMI": st.column_config.NumberColumn("Median AMI", help=_AMI_HELP),
            "Median ARI": st.column_config.NumberColumn("Median ARI", help=_ARI_HELP),
            "AMI range": st.column_config.TextColumn("AMI range", help=_AMI_HELP),
            "ARI range": st.column_config.TextColumn("ARI range", help=_ARI_HELP),
        },
        width="stretch",
    )


def _render_robustness(project_id: str):
    all_topics = TopicManager.list_topics(project_id)

    _ROB_MODES = ["Cross-validation", "Multi-run"]
    saved_mode = st.session_state.get("_rob_mode_saved")
    if saved_mode in _ROB_MODES and "rob_mode" not in st.session_state:
        st.session_state["rob_mode"] = saved_mode
    mode = st.radio("Method", _ROB_MODES, horizontal=True, key="rob_mode")
    st.session_state["_rob_mode_saved"] = mode

    if mode == "Cross-validation":
        topics = [t for t in all_topics if t.get("kind") == "clustering"]
        if not topics:
            st.info("No clustering results yet. Cross-validation requires a clustering result.")
            return

        topic_options = {f"{t['name']} ({t.get('n_clusters', '?')} clusters)": t["id"] for t in topics}
        keys = list(topic_options.keys())
        saved = st.session_state.get("_rob_cv_topic_saved")
        if saved in keys and "rob_cv_topic" not in st.session_state:
            st.session_state["rob_cv_topic"] = saved
        sel_label = st.selectbox("Topic result", keys, key="rob_cv_topic")
        st.session_state["_rob_cv_topic_saved"] = sel_label
        topic_id = topic_options[sel_label]

        n_splits = st.number_input("Number of folds (K)", 2, 20, 10, key="rob_splits")

        if st.button("Run cross-validation", type="primary", key="rob_cv_run"):
            job_id = start_job(
                st.session_state,
                TopicManager.compute_robustness,
                project_id,
                topic_id,
                int(n_splits),
                label="Running cross-validation…",
            )
            st.session_state["rob_job_id"] = job_id
            st.rerun()

    else:  # Multi-run
        topics = [t for t in all_topics if _is_nondeterministic(t)]
        if not topics:
            st.info(
                "No non-deterministic topic models found. "
                "Multi-run applies to LDA and BERTopic-like models using UMAP or t-SNE."
            )
            return

        topic_options = {f"{t['name']} ({t.get('n_clusters', '?')} clusters)": t["id"] for t in topics}
        keys = list(topic_options.keys())
        saved = st.session_state.get("_rob_mr_topic_saved")
        if saved in keys and "rob_mr_topic" not in st.session_state:
            st.session_state["rob_mr_topic"] = saved
        sel_label = st.selectbox("Topic result", keys, key="rob_mr_topic")
        st.session_state["_rob_mr_topic_saved"] = sel_label
        topic_id = topic_options[sel_label]

        n_runs = st.number_input("Number of runs", 2, 20, 5, key="rob_n_runs")

        if st.button("Run multi-run evaluation", type="primary", key="rob_mr_run"):
            job_id = start_job(
                st.session_state,
                TopicManager.compute_multi_run_robustness,
                project_id,
                topic_id,
                int(n_runs),
                label="Running multi-run evaluation…",
            )
            st.session_state["rob_job_id"] = job_id
            st.rerun()

    try:
        rob_results = TopicManager.list_robustness(project_id, topic_id)
    except Exception:
        rob_results = []

    if rob_results:
        st.markdown("**Past evaluations**")
        _robustness_table(rob_results)


# ── Comparison helpers ───────────────────────────────────────────────────────────

def _topic_labels(project_id: str, topic_id: str) -> dict:
    """Return {cluster_id (int): 'Topic N: word1, word2, …'} from cluster_info."""
    try:
        ci = TopicManager.load_cluster_info(project_id, topic_id)
    except Exception:
        return {}
    labels = {}
    for cid_str, info in ci.items():
        cid = int(cid_str)
        words = ", ".join(w for w, _ in info.get("top_terms", [])[:5])
        labels[cid] = f"Topic {cid}: {words}" if words else f"Topic {cid}"
    return labels


def _diagonal_col_order(cross: pd.DataFrame) -> list:
    """
    Reorder columns of *cross* so that the Hungarian-optimal matching falls
    on (or near) the diagonal (maximises the sum of diagonal-aligned cells).

    When #cols > #rows, unmatched columns are appended at the end (sorted
    numerically if possible, otherwise alphabetically).
    When #cols <= #rows, all columns are matched and none are left over.
    """
    from scipy.optimize import linear_sum_assignment

    matrix = cross.values  # (n_rows, n_cols)
    _, col_ind = linear_sum_assignment(-matrix)   # maximise → negate

    matched = [cross.columns[j] for j in col_ind]
    matched_set = set(col_ind)
    leftover = [cross.columns[j] for j in range(matrix.shape[1]) if j not in matched_set]
    try:
        leftover = sorted(leftover, key=float)
    except (ValueError, TypeError):
        leftover = sorted(leftover, key=str)
    return matched + leftover


# ── Comparison ───────────────────────────────────────────────────────────────────

def _render_compare(project_id: str):
    topics = TopicManager.list_topics(project_id)
    if not topics:
        st.info("Need at least one topic model to use comparisons.")
        return

    topic_options = {f"{t['name']} ({t.get('n_clusters', '?')} clusters)": t["id"] for t in topics}
    keys = list(topic_options.keys())

    mode = st.radio(
        "Compare",
        ["Model vs Model", "Model vs Variable"],
        horizontal=True,
        key="cmp_mode",
    )

    if mode == "Model vs Model":
        _render_compare_models(project_id, topic_options, keys)
    else:
        _render_compare_variable(project_id, topic_options, keys)


def _render_compare_models(project_id: str, topic_options: dict, keys: list):
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    if len(keys) < 2:
        st.info("Need at least 2 topic models to compare.")
        return

    sel_a = st.selectbox("Result A", keys, key="cmp_a")
    sel_b = st.selectbox("Result B", keys, key="cmp_b")

    if sel_a == sel_b:
        st.warning("Please select two different results.")
        return

    if st.button("Compare", key="cmp_btn"):
        id_a = topic_options[sel_a]
        id_b = topic_options[sel_b]
        labels_a = TopicManager.load_labels(project_id, id_a)["cluster_id"].values
        labels_b = TopicManager.load_labels(project_id, id_b)["cluster_id"].values

        mask = (labels_a != -1) & (labels_b != -1)
        if mask.sum() < 2:
            st.error("Not enough non-noise documents to compare.")
            return

        ami = adjusted_mutual_info_score(labels_a[mask], labels_b[mask])
        ari = adjusted_rand_score(labels_a[mask], labels_b[mask])

        col1, col2 = st.columns(2)
        col1.metric("AMI", f"{ami:.4f}", help=_AMI_HELP)
        col2.metric("ARI", f"{ari:.4f}", help=_ARI_HELP)

        df_cross = pd.DataFrame({"A": labels_a[mask], "B": labels_b[mask]})
        cross = pd.crosstab(df_cross["A"], df_cross["B"])
        top_a = cross.sum(axis=1).nlargest(20).index
        top_b = cross.sum(axis=0).nlargest(20).index
        cross = cross.loc[cross.index.isin(top_a), cross.columns.isin(top_b)]
        lbl_a = _topic_labels(project_id, id_a)
        lbl_b = _topic_labels(project_id, id_b)
        cross.index = [lbl_a.get(i, f"Topic {i}") for i in cross.index]
        cross.columns = [lbl_b.get(c, f"Topic {c}") for c in cross.columns]
        cross.index.name = sel_a
        cross.columns.name = sel_b
        st.dataframe(cross[_diagonal_col_order(cross)], width="stretch")


def _render_compare_variable(project_id: str, topic_options: dict, keys: list):
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    df_data = ProjectManager.load_data(project_id)
    eligible_cols = [c for c in df_data.columns if df_data[c].nunique() < 60]
    if not eligible_cols:
        st.info("No dataset variable with fewer than 60 unique values found.")
        return

    sel_topic = st.selectbox("Topic model", keys, key="cmp_var_topic")
    sel_col = st.selectbox("Dataset variable", eligible_cols, key="cmp_var_col")

    if st.button("Compare", key="cmp_var_btn"):
        topic_id = topic_options[sel_topic]
        labels_df = TopicManager.load_labels(project_id, topic_id).sort_values("doc_idx")
        cluster_labels = labels_df["cluster_id"].values
        var_values = df_data[sel_col].iloc[labels_df["doc_idx"].values].astype(str).values

        mask = cluster_labels != -1
        if mask.sum() < 2:
            st.error("Not enough non-noise documents to compare.")
            return

        cl = cluster_labels[mask]
        var = var_values[mask]

        ami = adjusted_mutual_info_score(cl, var)
        ari = adjusted_rand_score(cl, var)

        col1, col2 = st.columns(2)
        col1.metric("AMI", f"{ami:.4f}", help=_AMI_HELP)
        col2.metric("ARI", f"{ari:.4f}", help=_ARI_HELP)

        cross = pd.crosstab(cl, var, rownames=["Cluster"], colnames=[sel_col])
        lbl = _topic_labels(project_id, topic_id)
        cross.index = [lbl.get(i, f"Topic {i}") for i in cross.index]
        cross.index.name = sel_topic
        st.dataframe(cross[_diagonal_col_order(cross)], width="stretch")
