"""
Tab 1 – Projects: create, select, rename, delete projects.
"""
from __future__ import annotations

import streamlit as st

from src.project.manager import ProjectManager


def render():


    projects = ProjectManager.list_projects()

    # ── Create new project ─────────────────────────────────────────────────────
    if "exp_create_project" not in st.session_state:
        st.session_state["exp_create_project"] = not projects
    with st.expander("Create new project", expanded=st.session_state["exp_create_project"]):
        _render_create_form()

    # ── Existing projects ──────────────────────────────────────────────────────
    if projects:
        st.subheader("Existing projects")
        for proj in projects:
            _render_project_row(proj)
    else:
        st.info("No projects yet. Create one above.")


def _render_create_form():
    uploaded = st.file_uploader(
        "Upload dataset (CSV or Parquet)",
        type=["csv", "tsv", "parquet"],
        key="create_project_upload",
    )

    if uploaded is None:
        st.caption("Upload a file to configure the project.")
        return

    # Preview
    try:
        from src.project.data import load_file, get_text_columns
        df_preview = load_file(uploaded, uploaded.name)
        uploaded.seek(0)  # reset for later use
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    st.caption(f"{len(df_preview):,} rows × {len(df_preview.columns)} columns")
    st.dataframe(df_preview.head(5), width='stretch')

    cols = list(df_preview.columns)
    text_cols_default = get_text_columns(df_preview)

    with st.form("create_project_form"):
        name = st.text_input("Project name", value=uploaded.name.rsplit(".", 1)[0])
        text_cols = st.multiselect(
            "Text column(s)",
            options=cols,
            default=text_cols_default[:1] if text_cols_default else [],
            help="One or more columns whose text will be concatenated for embeddings.",
        )
        id_col = st.selectbox(
            "Document ID column (optional)",
            options=["(none)"] + cols,
            index=0,
        )
        submitted = st.form_submit_button("Create project", type="primary")

    if submitted:
        if not name.strip():
            st.error("Please enter a project name.")
            return
        if not text_cols:
            st.error("Please select at least one text column.")
            return
        real_id_col = None if id_col == "(none)" else id_col
        try:
            uploaded.seek(0)
            project_id = ProjectManager.create_project(
                name=name.strip(),
                uploaded_file=uploaded,
                text_cols=text_cols,
                id_col=real_id_col,
                filename=uploaded.name,
            )
            st.success(f"Project '{name}' created!")
            st.session_state["active_project_id"] = project_id
            st.rerun()
        except ValueError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Unexpected error: {e}")


def _render_project_row(proj: dict):
    pid = proj["project_id"]
    is_active = st.session_state.get("active_project_id") == pid

    active_pill = (
        "  <span style='background:#1a7a3e;color:white;padding:2px 8px;"
        "border-radius:10px;font-size:0.8em;font-weight:600'>✓ active</span>"
        if is_active else ""
    )
    label = f"**{proj['name']}**  — {proj.get('n_docs', '?'):,} docs{active_pill}"

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
        with c1:
            st.markdown(label, unsafe_allow_html=True)
            st.caption(
                f"Text cols: {', '.join(proj.get('text_cols', []))} | "
                f"ID col: {proj.get('id_col') or '—'} | "
                f"Created: {proj.get('created_at', '')[:10]}"
            )
        with c2:
            if st.button("Select", key=f"sel_{pid}", disabled=is_active):
                st.session_state["active_project_id"] = pid
                st.rerun()
        with c3:
            if st.button("Rename", key=f"ren_{pid}"):
                st.session_state[f"rename_open_{pid}"] = True

        with c4:
            if st.button("Delete", key=f"del_{pid}", type="secondary"):
                st.session_state[f"delete_confirm_{pid}"] = True

        # Rename inline
        if st.session_state.get(f"rename_open_{pid}"):
            new_name = st.text_input("New name", value=proj["name"], key=f"rename_input_{pid}")
            rc1, rc2 = st.columns(2)
            with rc1:
                if st.button("Save", key=f"rename_save_{pid}"):
                    ProjectManager.rename_project(pid, new_name)
                    st.session_state.pop(f"rename_open_{pid}", None)
                    st.rerun()
            with rc2:
                if st.button("Cancel", key=f"rename_cancel_{pid}"):
                    st.session_state.pop(f"rename_open_{pid}", None)
                    st.rerun()

        # Delete confirm
        if st.session_state.get(f"delete_confirm_{pid}"):
            st.warning(f"Delete project '{proj['name']}' and all its data? This cannot be undone.")
            dc1, dc2 = st.columns(2)
            with dc1:
                if st.button("Yes, delete", key=f"del_yes_{pid}", type="primary"):
                    if st.session_state.get("active_project_id") == pid:
                        st.session_state.pop("active_project_id", None)
                    ProjectManager.delete_project(pid)
                    st.session_state.pop(f"delete_confirm_{pid}", None)
                    st.rerun()
            with dc2:
                if st.button("Cancel", key=f"del_no_{pid}"):
                    st.session_state.pop(f"delete_confirm_{pid}", None)
                    st.rerun()
