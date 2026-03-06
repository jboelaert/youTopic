"""
Tab 3 – Visualization: compute/manage projections + interactive scatter plot.
"""
from __future__ import annotations

import time

import pandas as pd
import streamlit as st

from src.computation import cancel_job, clear_job, get_job_status, start_job
from src.embeddings.manager import EmbeddingManager
from src.project.manager import ProjectManager
from src.visualization.manager import VizManager


def render():


    project_id = st.session_state.get("active_project_id")
    if not project_id:
        st.info("Select a project in the **Projects** tab first.")
        return

    _render_job_progress(project_id)

    vizs = VizManager.list_vizs(project_id)

    if "exp_new_viz" not in st.session_state:
        st.session_state["exp_new_viz"] = len(vizs) == 0
    with st.expander("New visualization", expanded=st.session_state["exp_new_viz"]):
        _render_compute(project_id)

    with st.expander("Manage", expanded=False):
        _render_manage(project_id)

    # ── Interactive plot ───────────────────────────────────────────────────────
    if vizs:
        _render_plot(project_id, vizs)


# ── Progress ────────────────────────────────────────────────────────────────────

def _render_job_progress(project_id: str):
    job_id = st.session_state.get("viz_job_id")
    if not job_id:
        return
    status = get_job_status(st.session_state, job_id)
    if not status["done"]:
        st.info(status.get("progress_msg", "Computing…"))
        st.progress(status.get("progress", 0.0))
        if st.button("Cancel", key="viz_cancel"):
            cancel_job(st.session_state, job_id)
        time.sleep(0.3)
        st.rerun()
    else:
        if status.get("error"):
            st.error(f"Error: {status['error']}")
        else:
            st.success("Visualization computed!")
        clear_job(st.session_state, job_id)
        st.session_state.pop("viz_job_id", None)


# ── Compute ─────────────────────────────────────────────────────────────────────

def _render_compute(project_id: str):
    embeddings = EmbeddingManager.list_embeddings(project_id)
    if not embeddings:
        st.warning("No embeddings found. Compute an embedding first.")
        return

    emb_options = {e["name"]: e["id"] for e in embeddings}
    selected_emb_label = st.selectbox("Embedding", list(emb_options.keys()), key="viz_emb_sel")
    emb_id = emb_options[selected_emb_label]

    method = st.selectbox("Method", ["UMAP", "t-SNE", "PCA"], key="viz_method")

    params = {}
    if method == "UMAP":
        params["n_neighbors"] = st.number_input("n_neighbors", 2, 200, 15, key="viz_umap_nn")
        params["min_dist"] = st.slider("min_dist", 0.0, 1.0, 0.1, 0.01, key="viz_umap_md")
        params["metric"] = st.selectbox("Metric", ["cosine", "euclidean", "manhattan"], key="viz_umap_metric")
    elif method == "t-SNE":
        params["perplexity"] = st.number_input("Perplexity", 5, 500, 30, key="viz_tsne_perp")
        params["max_iter"] = st.number_input("Iterations", 250, 5000, 1000, key="viz_tsne_iter")
        params["metric"] = st.selectbox("Metric", ["cosine", "euclidean"], key="viz_tsne_metric")

    emb_name = selected_emb_label
    default_name = f"{method} {emb_name}"
    if st.session_state.get("_viz_name_combo") != (method, emb_id):
        st.session_state["viz_name"] = default_name
        st.session_state["_viz_name_combo"] = (method, emb_id)
    name = st.text_input("Visualization name", value=default_name, key="viz_name")

    if st.button("Compute visualization", type="primary", key="viz_compute_btn"):
        if not name.strip():
            st.error("Please enter a name.")
            return
        job_id = start_job(
            st.session_state,
            VizManager.compute,
            project_id,
            emb_id,
            name.strip(),
            method,
            params,
            label=f"Running {method}…",
        )
        st.session_state["viz_job_id"] = job_id
        st.session_state["_pending_viz_label"] = name.strip()
        st.rerun()


# ── Manage ──────────────────────────────────────────────────────────────────────

def _render_manage(project_id: str):
    vizs = VizManager.list_vizs(project_id)
    if not vizs:
        st.caption("No visualizations yet.")
        return

    for viz in vizs:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
            with c1:
                st.markdown(f"**{viz['name']}** — {viz.get('n_docs', '?'):,} docs")
                st.caption(viz.get("created_at", "")[:10])
            with c2:
                if st.button("Params", key=f"viz_params_{viz['id']}"):
                    k = f"viz_show_params_{viz['id']}"
                    st.session_state[k] = not st.session_state.get(k, False)
            with c3:
                if st.button("Rename", key=f"viz_ren_{viz['id']}"):
                    st.session_state[f"viz_rename_{viz['id']}"] = True
            with c4:
                if st.button("Delete", key=f"viz_del_{viz['id']}"):
                    st.session_state[f"viz_del_confirm_{viz['id']}"] = True

            if st.session_state.get(f"viz_show_params_{viz['id']}"):
                st.json(viz.get("params", {}), expanded=True)

            if st.session_state.get(f"viz_rename_{viz['id']}"):
                new = st.text_input("New name", value=viz["name"], key=f"viz_ren_val_{viz['id']}")
                r1, r2 = st.columns(2)
                with r1:
                    if st.button("Save", key=f"viz_ren_save_{viz['id']}"):
                        VizManager.rename(project_id, viz["id"], new)
                        st.session_state.pop(f"viz_rename_{viz['id']}", None)
                        st.rerun()
                with r2:
                    if st.button("Cancel", key=f"viz_ren_cancel_{viz['id']}"):
                        st.session_state.pop(f"viz_rename_{viz['id']}", None)
                        st.rerun()

            if st.session_state.get(f"viz_del_confirm_{viz['id']}"):
                st.warning("Delete this visualization?")
                d1, d2 = st.columns(2)
                with d1:
                    if st.button("Yes", key=f"viz_del_yes_{viz['id']}"):
                        VizManager.delete(project_id, viz["id"])
                        st.session_state.pop(f"viz_del_confirm_{viz['id']}", None)
                        st.rerun()
                with d2:
                    if st.button("No", key=f"viz_del_no_{viz['id']}"):
                        st.session_state.pop(f"viz_del_confirm_{viz['id']}", None)
                        st.rerun()


# ── Plot ─────────────────────────────────────────────────────────────────────────

def _render_plot(project_id: str, vizs: list):
    st.subheader("Plot")

    viz_options = {v["name"]: v["id"] for v in vizs}
    pending = st.session_state.pop("_pending_viz_label", None)
    if pending and pending in viz_options:
        st.session_state["plot_viz_sel"] = pending
    selected_viz_label = st.selectbox("Visualization", list(viz_options.keys()), key="plot_viz_sel")
    viz_id = viz_options[selected_viz_label]

    coords_df = VizManager.load_coords(project_id, viz_id)
    df_data = ProjectManager.load_data(project_id)
    project_meta = ProjectManager.get_project(project_id)

    # ── Color variable ─────────────────────────────────────────────────────────
    var_options = ["(none)"] + list(df_data.columns)
    selected_var = st.selectbox("Color by dataset variable", var_options, key="plot_color_var")

    color_col = None
    color_type = None  # "categorical" | "numeric"

    if selected_var != "(none)":
        series = df_data[selected_var]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        n_unique = series.nunique()

        if is_numeric and n_unique < 60:
            treat_as = st.radio(
                "Treat as",
                ["Categorical", "Numeric"],
                horizontal=True,
                key="plot_color_treat",
            )
            color_type = "categorical" if treat_as == "Categorical" else "numeric"
        elif is_numeric:
            color_type = "numeric"
        else:
            color_type = "categorical"

        color_col = selected_var
        coords_df = coords_df.copy()
        col_values = series.iloc[coords_df["doc_idx"].values].values
        if color_type == "categorical":
            col_values = pd.array(pd.Series(col_values).fillna("").astype(str))
        coords_df[color_col] = col_values

    text_cols = project_meta.get("text_cols", [])
    _render_scatter(coords_df, color_col, color_type, df_data, text_cols)


def _render_scatter(
    coords_df: pd.DataFrame,
    color_col,
    color_type,
    df_data: pd.DataFrame,
    text_cols: list,
):
    import plotly.express as px
    from src.config import PLOT_POINT_SIZE, PLOT_OPACITY
    from src.project.data import concat_text_columns

    hover_data = {"x": False, "y": False, "doc_id": True}
    if color_col:
        hover_data[color_col] = True

    fig_kwargs = dict(
        x="x", y="y",
        hover_data=hover_data,
        custom_data=["doc_idx", "doc_id"],
        opacity=PLOT_OPACITY,
    )

    if color_col and color_type == "categorical":
        fig_kwargs["color"] = color_col
        vals = coords_df[color_col].unique()
        try:
            sorted_vals = sorted(vals, key=lambda v: float(v))
        except (ValueError, TypeError):
            sorted_vals = sorted(vals, key=lambda v: str(v))
        fig_kwargs["category_orders"] = {color_col: sorted_vals}
    elif color_col and color_type == "numeric":
        fig_kwargs["color"] = color_col

    fig = px.scatter(coords_df, **fig_kwargs)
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
        legend_title_text=color_col or "",
    )

    plot_col, detail_col = st.columns([3, 1])

    with plot_col:
        event = st.plotly_chart(fig, width="stretch", on_select="rerun", key="main_scatter")

    with detail_col:
        st.markdown("**Document**")
        selected_points = event.get("selection", {}).get("points", []) if event else []
        if selected_points:
            pt = selected_points[0]
            customdata = pt.get("customdata", [])
            doc_idx = int(customdata[0]) if len(customdata) > 0 else None
            doc_id = str(customdata[1]) if len(customdata) > 1 else None
            if doc_idx is not None:
                st.markdown(f"**ID:** {doc_id or doc_idx}")
                if color_col:
                    matches = coords_df[coords_df["doc_idx"] == doc_idx]
                    if not matches.empty:
                        val = matches.iloc[0][color_col]
                        st.markdown(f"**{color_col}:** {val}")
                st.divider()
                if text_cols:
                    full_text = concat_text_columns(df_data.iloc[[doc_idx]], text_cols).iloc[0]
                    st.text(full_text)
            if len(selected_points) > 1:
                st.caption(f"+{len(selected_points) - 1} more selected")
        else:
            st.caption("Click a point to inspect it.")
