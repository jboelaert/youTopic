"""
Tab 2 – Embeddings: compute and manage embeddings + model management.
"""
from __future__ import annotations

import time

import streamlit as st

from src.computation import cancel_job, clear_job, get_job_status, start_job
from src.embeddings.manager import EmbeddingManager


def render():


    project_id = st.session_state.get("active_project_id")
    if not project_id:
        st.info("Select a project in the **Projects** tab first.")
        return

    _render_job_progress(project_id)

    embeddings = EmbeddingManager.list_embeddings(project_id)

    if "exp_new_emb" not in st.session_state:
        st.session_state["exp_new_emb"] = len(embeddings) == 0
    with st.expander("New embedding", expanded=st.session_state["exp_new_emb"]):
        _render_compute(project_id)

    with st.expander("Import embeddings", expanded=False):
        _render_import(project_id)

    with st.expander("Model management", expanded=False):
        _render_model_mgmt()

    _render_manage(project_id)


# ── Progress ────────────────────────────────────────────────────────────────────

def _render_job_progress(project_id: str):
    job_id = st.session_state.get("emb_job_id")
    if not job_id:
        return
    status = get_job_status(st.session_state, job_id)
    if not status["done"]:
        st.info(status.get("progress_msg", "Computing…"))
        st.progress(status.get("progress", 0.0))
        if st.button("Cancel", key="emb_cancel"):
            cancel_job(st.session_state, job_id)
        time.sleep(0.3)
        st.rerun()
    else:
        if status.get("error"):
            st.error(f"Error: {status['error']}")
        else:
            st.success("Embedding computed successfully!")
        clear_job(st.session_state, job_id)
        st.session_state.pop("emb_job_id", None)


# ── Compute ─────────────────────────────────────────────────────────────────────

def _render_compute(project_id: str):
    saved_method = st.session_state.get("_emb_method_saved")
    if saved_method and "emb_method" not in st.session_state:
        st.session_state["emb_method"] = saved_method
    method = st.selectbox(
        "Method",
        ["sentence-transformers", "fasttext", "DTM"],
        key="emb_method",
    )
    st.session_state["_emb_method_saved"] = method

    actual_method = method
    if method == "sentence-transformers":
        params = _st_params()
        default_name = params.get("model_name", method).split("/")[-1]
        combo = (method, params.get("model_name", ""))
    elif method == "fasttext":
        params = _ft_params()
        if "model_file" in params:
            default_name = f"fastText {params['model_file'].removesuffix('.bin')}"
            combo = (method, params.get("model_file", ""))
        else:
            default_name = f"fastText {params.get('lang', '')}"
            combo = (method, params.get("lang", ""))
    else:  # DTM
        actual_method, params = _dtm_params()
        default_name = "DTM"
        combo = ("DTM",)
    if st.session_state.get("_emb_name_combo") != combo:
        st.session_state["emb_name"] = default_name
        st.session_state["_emb_name_combo"] = combo
    name = st.text_input("Embedding name", key="emb_name")

    if st.button("Compute embedding", type="primary", key="emb_compute_btn"):
        if not name.strip():
            st.error("Please enter a name.")
            return
        job_id = start_job(
            st.session_state,
            EmbeddingManager.compute,
            project_id,
            name.strip(),
            actual_method,
            params,
            label=f"Computing {method} embedding…",
        )
        st.session_state["emb_job_id"] = job_id
        st.rerun()


DEFAULT_ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _st_params() -> dict:
    from src.embeddings.transformers_embed import list_local_models
    local = list_local_models()
    # Convert __-format dir names back to HF model IDs
    local_ids = [m.replace("__", "/") for m in local]
    # Always offer the default model even if not yet downloaded
    options = local_ids if DEFAULT_ST_MODEL in local_ids else [DEFAULT_ST_MODEL] + local_ids
    if len(options) == 1 and options[0] == DEFAULT_ST_MODEL and DEFAULT_ST_MODEL not in local_ids:
        st.caption("Only the default model is listed. Download more in **Model management**.")
    model_name = st.selectbox("Model", options, key="emb_st_model")
    batch_size = st.number_input("Batch size", min_value=1, value=256, key="emb_batch")
    task = st.text_input(
        "Task (optional)",
        value="clustering",
        key="emb_st_task",
        help="Task name passed to encode(). Required by some models (e.g. Jina v5); ignored by standard models. Common values: clustering, retrieval, text-matching. Clear to omit.",
    )
    params = {"model_name": model_name, "batch_size": int(batch_size)}
    if task.strip():
        params["task"] = task.strip()
    return params


def _ft_params() -> dict:
    from src.config import FASTTEXT_LANGUAGES
    from src.embeddings.fasttext_embed import list_downloaded_languages, list_custom_models
    source = st.radio("Source", ["Official language model", "Custom binary"],
                      key="emb_ft_source", horizontal=True)
    if source == "Official language model":
        downloaded = list_downloaded_languages()
        lang = st.selectbox(
            "Language",
            FASTTEXT_LANGUAGES,
            index=FASTTEXT_LANGUAGES.index("en") if "en" in FASTTEXT_LANGUAGES else 0,
            key="emb_ft_lang",
        )
        if lang not in downloaded:
            st.warning(f"Model for '{lang}' not downloaded — use **Model management** to download it.")
        return {"lang": lang}
    else:
        custom = list_custom_models()
        if not custom:
            st.warning(f"No custom `.bin` files found in `models/fasttext/`. Place your model there.")
            return {"model_file": ""}
        model_file = st.selectbox("Model file", custom, key="emb_ft_custom")
        return {"model_file": model_file}


def _dtm_params() -> tuple:
    weighting = st.selectbox("Weighting", ["TF-IDF", "Count"], key="emb_dtm_weight")
    actual_method = "tfidf" if weighting == "TF-IDF" else "count"
    max_features = st.number_input("Max features", min_value=100, max_value=500_000, value=10_000, key="emb_dtm_mf")
    min_df = st.number_input("Min document frequency", min_value=1, max_value=100, value=2, key="emb_dtm_mindf")
    max_df = st.slider("Max document frequency (%)", 1, 100, 95, key="emb_dtm_maxdf") / 100
    ng_min = st.number_input("N-gram min", min_value=1, max_value=3, value=1, key="emb_ng_min")
    ng_max = st.number_input("N-gram max", min_value=1, max_value=3, value=1, key="emb_ng_max")
    params = {
        "max_features": int(max_features),
        "min_df": int(min_df),
        "max_df": float(max_df),
        "ngram_range": [int(ng_min), int(ng_max)],
    }
    if actual_method == "tfidf":
        params["sublinear_tf"] = st.checkbox("Sublinear TF scaling", value=True, key="emb_sublinear")
    return actual_method, params


# ── Import ──────────────────────────────────────────────────────────────────────

def _render_import(project_id: str):
    from src.project.data import load_file
    from src.project.manager import ProjectManager

    uploaded = st.file_uploader(
        "File (CSV or Parquet)",
        type=["csv", "parquet"],
        key="emb_import_file",
    )
    if uploaded is None:
        return

    try:
        df = load_file(uploaded, uploaded.name)
    except Exception as e:
        st.error(f"Could not read file: {e}")
        return

    st.caption(f"{len(df):,} rows · {len(df.columns)} columns")

    meta = ProjectManager.get_project(project_id)
    dataset_id_col = meta.get("id_col")

    if dataset_id_col:
        cols = list(df.columns)
        default_idx = cols.index(dataset_id_col) if dataset_id_col in cols else 0
        id_col = st.selectbox(
            "ID column (in imported file)",
            cols,
            index=default_idx,
            key="emb_import_id_col",
        )
    else:
        id_col = None
        st.info(
            "This project has no ID column — rows will be matched by position. "
            "The imported file must have the same number of rows as the dataset."
        )

    name = st.text_input(
        "Embedding name",
        value=uploaded.name.rsplit(".", 1)[0],
        key="emb_import_name",
    )

    if st.button("Import", type="primary", key="emb_import_btn"):
        if not name.strip():
            st.error("Please enter a name.")
            return
        try:
            EmbeddingManager.import_embeddings(project_id, name.strip(), df, id_col)
            st.success("Embeddings imported successfully!")
            st.rerun()
        except ValueError as e:
            st.error(str(e))


# ── Manage ──────────────────────────────────────────────────────────────────────

def _render_manage(project_id: str):
    embeddings = EmbeddingManager.list_embeddings(project_id)
    if not embeddings:
        return
    for emb in embeddings:
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([4, 1, 1, 1])
            with c1:
                shape = emb.get("shape", [])
                st.markdown(f"**{emb['name']}** — {shape[0]:,} × {shape[1] if len(shape) > 1 else '?'}")
                st.caption(emb.get("created_at", "")[:10])
            with c2:
                if st.button("Params", key=f"emb_params_{emb['id']}"):
                    k = f"emb_show_params_{emb['id']}"
                    st.session_state[k] = not st.session_state.get(k, False)
            with c3:
                if st.button("Rename", key=f"emb_ren_{emb['id']}"):
                    st.session_state[f"emb_rename_{emb['id']}"] = True
            with c4:
                if st.button("Delete", key=f"emb_del_{emb['id']}"):
                    st.session_state[f"emb_del_confirm_{emb['id']}"] = True

            if st.session_state.get(f"emb_show_params_{emb['id']}"):
                st.json(emb.get("params", {}), expanded=True)

            if st.session_state.get(f"emb_rename_{emb['id']}"):
                new = st.text_input("New name", value=emb["name"], key=f"emb_ren_val_{emb['id']}")
                r1, r2 = st.columns(2)
                with r1:
                    if st.button("Save", key=f"emb_ren_save_{emb['id']}"):
                        EmbeddingManager.rename(project_id, emb["id"], new)
                        st.session_state.pop(f"emb_rename_{emb['id']}", None)
                        st.rerun()
                with r2:
                    if st.button("Cancel", key=f"emb_ren_cancel_{emb['id']}"):
                        st.session_state.pop(f"emb_rename_{emb['id']}", None)
                        st.rerun()

            if st.session_state.get(f"emb_del_confirm_{emb['id']}"):
                st.warning("Delete this embedding?")
                d1, d2 = st.columns(2)
                with d1:
                    if st.button("Yes", key=f"emb_del_yes_{emb['id']}"):
                        EmbeddingManager.delete(project_id, emb["id"])
                        st.session_state.pop(f"emb_del_confirm_{emb['id']}", None)
                        st.rerun()
                with d2:
                    if st.button("No", key=f"emb_del_no_{emb['id']}"):
                        st.session_state.pop(f"emb_del_confirm_{emb['id']}", None)
                        st.rerun()


# ── Model management ─────────────────────────────────────────────────────────────

def _render_model_mgmt():
    from src.embeddings.transformers_embed import (
        SUGGESTED_MODELS, list_local_models,
        download_model as st_download, delete_model as st_delete,
    )

    st.markdown("**Sentence-Transformers**")
    local_st = list_local_models()
    local_ids = [m.replace("__", "/") for m in local_st]

    # Downloaded models with delete buttons
    if local_ids:
        for m_dir, m_id in zip(local_st, local_ids):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"`{m_id}`")
            with c2:
                if st.button("Delete", key=f"st_del_{m_dir}"):
                    st_delete(m_dir)
                    st.rerun()
    else:
        st.caption("No sentence-transformers models downloaded yet.")

    # Download: suggested list or custom HF model ID
    not_downloaded = [m for m in SUGGESTED_MODELS if m.replace("/", "__") not in local_st]
    dl_options = not_downloaded + ["Custom…"]
    sel = st.selectbox("Download model", dl_options, key="st_dl_sel")
    if sel == "Custom…":
        model_to_dl = st.text_input("HuggingFace model ID", placeholder="e.g. BAAI/bge-small-en-v1.5", key="st_dl_custom")
    else:
        model_to_dl = sel
    if st.button("Download", key="st_dl_btn", disabled=not model_to_dl):
        job_id = start_job(
            st.session_state,
            st_download,
            model_to_dl,
            label=f"Downloading {model_to_dl}…",
        )
        st.session_state["st_dl_job_id"] = job_id
        st.rerun()

    st_job = st.session_state.get("st_dl_job_id")
    if st_job:
        status = get_job_status(st.session_state, st_job)
        if not status["done"]:
            st.info(status.get("progress_msg", "Downloading…"))
            st.progress(status.get("progress", 0.0))
            time.sleep(0.5)
            st.rerun()
        else:
            if status.get("error"):
                st.error(status["error"])
            else:
                st.success("Model downloaded!")
            clear_job(st.session_state, st_job)
            st.session_state.pop("st_dl_job_id", None)

    st.divider()
    st.markdown("**FastText**")
    from src.embeddings.fasttext_embed import list_downloaded_languages, download_model as ft_download, delete_model as ft_delete
    from src.config import FASTTEXT_LANGUAGES

    downloaded = list_downloaded_languages()
    if downloaded:
        for lang in downloaded:
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"`cc.{lang}.300.bin`")
            with c2:
                if st.button("Delete", key=f"ft_del_{lang}"):
                    ft_delete(lang)
                    st.rerun()

    remaining = [l for l in FASTTEXT_LANGUAGES if l not in downloaded]
    if remaining:
        lang_to_dl = st.selectbox("Download a language model", remaining, key="ft_dl_lang")
        if st.button("Download", key="ft_dl_btn"):
            job_id = start_job(
                st.session_state,
                ft_download,
                lang_to_dl,
                label=f"Downloading fastText model for '{lang_to_dl}'…",
            )
            st.session_state["ft_dl_job_id"] = job_id
            st.rerun()

    ft_job = st.session_state.get("ft_dl_job_id")
    if ft_job:
        status = get_job_status(st.session_state, ft_job)
        if not status["done"]:
            st.info(status.get("progress_msg", "Downloading…"))
            st.progress(status.get("progress", 0.0))
            time.sleep(0.5)
            st.rerun()
        else:
            if status.get("error"):
                st.error(status["error"])
            else:
                st.success("Model downloaded!")
            clear_job(st.session_state, ft_job)
            st.session_state.pop("ft_dl_job_id", None)
