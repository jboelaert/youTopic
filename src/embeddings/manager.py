"""
EmbeddingManager: compute / list / rename / delete embeddings for a project.

Each embedding is stored as <project_dir>/embeddings/<id>.parquet
The index is maintained in <project_dir>/embeddings/index.json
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
from src.project.data import prepare_corpus
from src.project.manager import ProjectManager


def _unique_name(existing: List[str], name: str) -> str:
    if name not in existing:
        return name
    i = 2
    while f"{name} ({i})" in existing:
        i += 1
    return f"{name} ({i})"


class EmbeddingManager:

    # ── Index helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _index_path(project_id: str) -> Path:
        return PROJECTS_DIR / project_id / "embeddings" / "index.json"

    @staticmethod
    def _load_index(project_id: str) -> List[Dict]:
        p = EmbeddingManager._index_path(project_id)
        if not p.exists():
            return []
        with open(p) as f:
            return json.load(f)

    @staticmethod
    def _save_index(project_id: str, index: List[Dict]) -> None:
        p = EmbeddingManager._index_path(project_id)
        with open(p, "w") as f:
            json.dump(index, f, indent=2)

    # ── Listing ────────────────────────────────────────────────────────────────

    @staticmethod
    def list_embeddings(project_id: str) -> List[Dict]:
        return EmbeddingManager._load_index(project_id)

    @staticmethod
    def get_embedding_meta(project_id: str, emb_id: str) -> Optional[Dict]:
        for e in EmbeddingManager._load_index(project_id):
            if e["id"] == emb_id:
                return e
        return None

    # ── Load matrix ───────────────────────────────────────────────────────────

    @staticmethod
    def load_matrix(project_id: str, emb_id: str) -> np.ndarray:
        path = PROJECTS_DIR / project_id / "embeddings" / f"{emb_id}.parquet"
        df = pd.read_parquet(path)
        return df.values.astype(np.float32)

    # ── Compute ────────────────────────────────────────────────────────────────

    @staticmethod
    def compute(
        project_id: str,
        name: str,
        method: str,
        params: Dict,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """
        Compute embeddings and save to disk.

        *method*: "sentence-transformers" | "fasttext" | "tfidf" | "count"
        Returns the new embedding id.
        """
        meta = ProjectManager.get_project(project_id)
        df = ProjectManager.load_data(project_id)
        texts, doc_ids = prepare_corpus(df, meta["text_cols"], meta.get("id_col"))

        if progress_cb:
            progress_cb(0.01, "Preparing corpus…")

        if method == "sentence-transformers":
            from src.embeddings.transformers_embed import encode
            matrix = encode(
                texts,
                model_name=params["model_name"],
                batch_size=params.get("batch_size", 32),
                task=params.get("task"),
                progress_cb=progress_cb,
            )
        elif method == "fasttext":
            from src.embeddings.fasttext_embed import encode
            matrix = encode(
                texts,
                lang=params.get("lang"),
                model_file=params.get("model_file"),
                progress_cb=progress_cb,
            )
        elif method in ("tfidf", "count"):
            from src.embeddings.dtm_embed import encode
            matrix = encode(
                texts,
                method=method,
                max_features=params.get("max_features", 10_000),
                min_df=params.get("min_df", 2),
                max_df=params.get("max_df", 0.95),
                ngram_range=tuple(params.get("ngram_range", [1, 1])),
                sublinear_tf=params.get("sublinear_tf", True),
                progress_cb=progress_cb,
            )
        else:
            raise ValueError(f"Unknown embedding method: {method}")

        # Save matrix
        emb_id = str(uuid.uuid4())
        emb_dir = PROJECTS_DIR / project_id / "embeddings"
        cols = [f"d{i}" for i in range(matrix.shape[1])]
        pd.DataFrame(matrix, columns=cols).to_parquet(emb_dir / f"{emb_id}.parquet", index=False)

        # Update index
        index = EmbeddingManager._load_index(project_id)
        name = _unique_name([e["name"] for e in index], name)
        index.append({
            "id": emb_id,
            "name": name,
            "method": method,
            "params": params,
            "shape": list(matrix.shape),
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        EmbeddingManager._save_index(project_id, index)

        if progress_cb:
            progress_cb(1.0, "Embedding saved.")

        return emb_id

    # ── Import ─────────────────────────────────────────────────────────────────

    @staticmethod
    def import_embeddings(
        project_id: str,
        name: str,
        df_import: pd.DataFrame,
        id_col: Optional[str],
    ) -> str:
        """
        Import embeddings from *df_import* into the project.

        If *id_col* is given, rows are matched to the dataset by ID value;
        rows in *df_import* whose ID is not in the dataset are discarded.
        All dataset IDs must be present in *df_import*.

        If *id_col* is None (project has no ID column), rows are matched
        positionally — *df_import* must have the same number of rows as the
        dataset.

        All columns except *id_col* must be numeric (embedding dimensions).
        Returns the new embedding id.
        """
        meta = ProjectManager.get_project(project_id)
        dataset_df = ProjectManager.load_data(project_id)
        n_docs = len(dataset_df)

        if id_col is not None:
            dataset_id_col = meta.get("id_col")
            if dataset_id_col and dataset_id_col in dataset_df.columns:
                dataset_ids = dataset_df[dataset_id_col].astype(str).tolist()
            else:
                dataset_ids = [str(i) for i in range(n_docs)]

            import_ids = df_import[id_col].astype(str)
            if import_ids.duplicated().any():
                raise ValueError("The ID column in the imported file contains duplicate values.")

            missing = set(dataset_ids) - set(import_ids)
            if missing:
                n = len(missing)
                examples = sorted(missing)[:5]
                raise ValueError(
                    f"{n} dataset ID(s) not found in the imported file. "
                    f"First missing: {examples}"
                )

            emb_cols = [
                c for c in df_import.columns
                if c != id_col and pd.api.types.is_numeric_dtype(df_import[c])
            ]
            if not emb_cols:
                raise ValueError(
                    "No numeric columns found in the imported file (excluding the ID column)."
                )

            matrix = df_import.set_index(id_col)[emb_cols].loc[dataset_ids].values.astype(np.float32)

        else:
            if len(df_import) != n_docs:
                raise ValueError(
                    f"Row count mismatch: dataset has {n_docs} rows, "
                    f"imported file has {len(df_import)} rows."
                )
            emb_cols = [
                c for c in df_import.columns
                if pd.api.types.is_numeric_dtype(df_import[c])
            ]
            if not emb_cols:
                raise ValueError("No numeric columns found in the imported file.")
            matrix = df_import[emb_cols].values.astype(np.float32)

        emb_id = str(uuid.uuid4())
        emb_dir = PROJECTS_DIR / project_id / "embeddings"
        cols = [f"d{i}" for i in range(matrix.shape[1])]
        pd.DataFrame(matrix, columns=cols).to_parquet(emb_dir / f"{emb_id}.parquet", index=False)

        index = EmbeddingManager._load_index(project_id)
        name = _unique_name([e["name"] for e in index], name)
        index.append({
            "id": emb_id,
            "name": name,
            "method": "import",
            "params": {"source_id_col": id_col, "n_dims": matrix.shape[1]},
            "shape": list(matrix.shape),
            "created_at": datetime.now(timezone.utc).isoformat(),
        })
        EmbeddingManager._save_index(project_id, index)
        return emb_id

    # ── Rename ─────────────────────────────────────────────────────────────────

    @staticmethod
    def rename(project_id: str, emb_id: str, new_name: str) -> None:
        index = EmbeddingManager._load_index(project_id)
        for e in index:
            if e["id"] == emb_id:
                e["name"] = new_name
                break
        EmbeddingManager._save_index(project_id, index)

    # ── Delete ─────────────────────────────────────────────────────────────────

    @staticmethod
    def delete(project_id: str, emb_id: str) -> None:
        # Remove file
        p = PROJECTS_DIR / project_id / "embeddings" / f"{emb_id}.parquet"
        if p.exists():
            p.unlink()
        # Update index
        index = [e for e in EmbeddingManager._load_index(project_id) if e["id"] != emb_id]
        EmbeddingManager._save_index(project_id, index)
