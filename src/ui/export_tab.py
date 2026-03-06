"""
Tab 5 – Export: download project data with optional topic labels and coordinates.
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from src.embeddings.manager import EmbeddingManager
from src.project.manager import ProjectManager
from src.topics.manager import TopicManager
from src.visualization.manager import VizManager


def render():


    project_id = st.session_state.get("active_project_id")
    if not project_id:
        st.info("Select a project in the **Projects** tab first.")
        return

    df = ProjectManager.load_data(project_id)
    project_meta = ProjectManager.get_project(project_id)
    project_name = project_meta.get("name", "export").replace(" ", "_")

    st.markdown(f"**Project:** {project_meta.get('name')} — {len(df):,} documents")

    # ── Optional enrichments ────────────────────────────────────────────────────
    st.subheader("Add columns to export")

    topics = TopicManager.list_topics(project_id)
    vizs = VizManager.list_vizs(project_id)

    selected_topics = []
    selected_vizs = []

    if topics:
        topic_labels = {f"{t['name']} ({t['method']})": t["id"] for t in topics}
        chosen_topics = st.multiselect(
            "Include topic labels",
            list(topic_labels.keys()),
            key="export_topics",
        )
        selected_topics = [topic_labels[k] for k in chosen_topics]

    if vizs:
        viz_labels = {f"{v['name']} ({v['method']})": v["id"] for v in vizs}
        chosen_vizs = st.multiselect(
            "Include 2-D coordinates",
            list(viz_labels.keys()),
            key="export_vizs",
        )
        selected_vizs = [viz_labels[k] for k in chosen_vizs]

    # ── Build export DataFrame ──────────────────────────────────────────────────
    export_df = df.copy()

    for topic_id in selected_topics:
        meta = TopicManager.get_topic_meta(project_id, topic_id)
        lbl_name = meta["name"].replace(" ", "_") if meta else topic_id[:8]
        labels_df = TopicManager.load_labels(project_id, topic_id)
        export_df[f"cluster_{lbl_name}"] = labels_df["cluster_id"].values

    for viz_id in selected_vizs:
        meta = VizManager.get_viz_meta(project_id, viz_id)
        viz_name = meta["name"].replace(" ", "_") if meta else viz_id[:8]
        coords_df = VizManager.load_coords(project_id, viz_id)
        export_df[f"x_{viz_name}"] = coords_df["x"].values
        export_df[f"y_{viz_name}"] = coords_df["y"].values

    st.dataframe(export_df.head(10), width='stretch')
    st.caption(f"Preview: first 10 of {len(export_df):,} rows, {len(export_df.columns)} columns")

    # ── Download buttons ────────────────────────────────────────────────────────
    st.subheader("Download")
    c1, c2 = st.columns(2)

    with c1:
        csv_buf = io.StringIO()
        export_df.to_csv(csv_buf, index=False)
        st.download_button(
            "Download CSV",
            data=csv_buf.getvalue().encode("utf-8"),
            file_name=f"{project_name}_export.csv",
            mime="text/csv",
            width='stretch',
        )

    with c2:
        parquet_buf = io.BytesIO()
        export_df.to_parquet(parquet_buf, index=False)
        st.download_button(
            "Download Parquet",
            data=parquet_buf.getvalue(),
            file_name=f"{project_name}_export.parquet",
            mime="application/octet-stream",
            width='stretch',
        )
