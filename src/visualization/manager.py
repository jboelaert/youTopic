"""
VizManager: compute 2-D projections (UMAP / t-SNE / PCA) and save coordinates.

Each visualization is stored as <project_dir>/visualizations/<id>.parquet
Columns: x, y, doc_idx, doc_id
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import PROJECTS_DIR
from src.embeddings.manager import EmbeddingManager
from src.project.manager import ProjectManager


def _unique_name(existing: List[str], name: str) -> str:
    if name not in existing:
        return name
    i = 2
    while f"{name} ({i})" in existing:
        i += 1
    return f"{name} ({i})"


class VizManager:

    # ── Index helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _index_path(project_id: str) -> Path:
        return PROJECTS_DIR / project_id / "visualizations" / "index.json"

    @staticmethod
    def _load_index(project_id: str) -> List[Dict]:
        p = VizManager._index_path(project_id)
        if not p.exists():
            return []
        with open(p) as f:
            return json.load(f)

    @staticmethod
    def _save_index(project_id: str, index: List[Dict]) -> None:
        with open(VizManager._index_path(project_id), "w") as f:
            json.dump(index, f, indent=2)

    # ── Listing ────────────────────────────────────────────────────────────────

    @staticmethod
    def list_vizs(project_id: str) -> List[Dict]:
        return VizManager._load_index(project_id)

    @staticmethod
    def get_viz_meta(project_id: str, viz_id: str) -> Optional[Dict]:
        for v in VizManager._load_index(project_id):
            if v["id"] == viz_id:
                return v
        return None

    # ── Load coordinates ───────────────────────────────────────────────────────

    @staticmethod
    def load_coords(project_id: str, viz_id: str) -> pd.DataFrame:
        """Return DataFrame with columns [x, y, doc_idx, doc_id]."""
        path = PROJECTS_DIR / project_id / "visualizations" / f"{viz_id}.parquet"
        return pd.read_parquet(path)

    # ── Compute ────────────────────────────────────────────────────────────────

    @staticmethod
    def compute(
        project_id: str,
        emb_id: str,
        name: str,
        method: str,
        params: Dict,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """
        Compute 2-D coordinates from an embedding.

        *method*: "UMAP" | "t-SNE" | "PCA"
        Returns the new viz_id.
        """
        if progress_cb:
            progress_cb(0.05, "Loading embedding matrix…")

        matrix = EmbeddingManager.load_matrix(project_id, emb_id)
        project_meta = ProjectManager.get_project(project_id)
        df_data = ProjectManager.load_data(project_id)

        id_col = project_meta.get("id_col")
        if id_col and id_col in df_data.columns:
            doc_ids = df_data[id_col].astype(str).tolist()
        else:
            doc_ids = [str(i) for i in range(len(df_data))]

        if progress_cb:
            progress_cb(0.15, f"Running {method}…")

        coords = VizManager._reduce(matrix, method, params, progress_cb)

        # Build output DataFrame
        n = len(coords)
        viz_df = pd.DataFrame({
            "x": coords[:, 0].astype(np.float32),
            "y": coords[:, 1].astype(np.float32),
            "doc_idx": np.arange(n, dtype=np.int32),
            "doc_id": doc_ids,
        })

        # Save
        viz_id = str(uuid.uuid4())
        viz_dir = PROJECTS_DIR / project_id / "visualizations"
        viz_df.to_parquet(viz_dir / f"{viz_id}.parquet", index=False)

        # Update index
        index = VizManager._load_index(project_id)
        name = _unique_name([v["name"] for v in index], name)
        index.append({
            "id": viz_id,
            "name": name,
            "method": method,
            "params": params,
            "emb_id": emb_id,
            "n_docs": n,
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        VizManager._save_index(project_id, index)

        if progress_cb:
            progress_cb(1.0, "Visualization saved.")

        return viz_id

    @staticmethod
    def _reduce(
        matrix: np.ndarray,
        method: str,
        params: Dict,
        progress_cb: Optional[Callable] = None,
    ) -> np.ndarray:
        """Run dimensionality reduction and return (n, 2) array."""
        if method == "UMAP":
            from src.topics.clustering import _ensure_umap_ready
            _ensure_umap_ready(progress_cb, frac=0.15)
            import umap
            reducer = umap.UMAP(
                n_components=2,
                n_neighbors=params.get("n_neighbors", 15),
                min_dist=params.get("min_dist", 0.1),
                metric=params.get("metric", "cosine"),
                random_state=params.get("random_state", None),
            )
            coords = reducer.fit_transform(matrix)

        elif method == "t-SNE":
            from sklearn.manifold import TSNE
            reducer = TSNE(
                n_components=2,
                perplexity=params.get("perplexity", 30),
                learning_rate=params.get("learning_rate", "auto"),
                max_iter=params.get("max_iter", 1000),
                metric=params.get("metric", "cosine"),
                random_state=params.get("random_state", None),
                init="pca",
            )
            coords = reducer.fit_transform(matrix)

        elif method == "PCA":
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=params.get("random_state", None))
            coords = reducer.fit_transform(matrix)

        else:
            raise ValueError(f"Unknown visualization method: {method}")

        return coords.astype(np.float32)

    # ── Rename / Delete ────────────────────────────────────────────────────────

    @staticmethod
    def rename(project_id: str, viz_id: str, new_name: str) -> None:
        index = VizManager._load_index(project_id)
        for v in index:
            if v["id"] == viz_id:
                v["name"] = new_name
                break
        VizManager._save_index(project_id, index)

    @staticmethod
    def delete(project_id: str, viz_id: str) -> None:
        p = PROJECTS_DIR / project_id / "visualizations" / f"{viz_id}.parquet"
        if p.exists():
            p.unlink()
        index = [v for v in VizManager._load_index(project_id) if v["id"] != viz_id]
        VizManager._save_index(project_id, index)
