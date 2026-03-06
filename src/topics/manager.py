"""
TopicManager: CRUD + comparison for topic results.

Storage layout per result:
  <project_dir>/topics/<id>/
      metadata.json
      labels.parquet          (doc_idx → cluster_id)
      cluster_info.json       (top terms + top doc indices per cluster)
      robustness/
          <rob_id>.json
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.config import PROJECTS_DIR, CTFIDF_TOP_N_TERMS
from src.embeddings.manager import EmbeddingManager
from src.project.data import prepare_corpus
from src.project.manager import ProjectManager
from src.topics.ctfidf import compute_ctfidf


def _unique_name(existing: List[str], name: str) -> str:
    if name not in existing:
        return name
    i = 2
    while f"{name} ({i})" in existing:
        i += 1
    return f"{name} ({i})"


class TopicManager:

    # ── Index helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _index_path(project_id: str) -> Path:
        return PROJECTS_DIR / project_id / "topics" / "index.json"

    @staticmethod
    def _load_index(project_id: str) -> List[Dict]:
        p = TopicManager._index_path(project_id)
        if not p.exists():
            return []
        with open(p) as f:
            return json.load(f)

    @staticmethod
    def _save_index(project_id: str, index: List[Dict]) -> None:
        with open(TopicManager._index_path(project_id), "w") as f:
            json.dump(index, f, indent=2)

    @staticmethod
    def topic_dir(project_id: str, topic_id: str) -> Path:
        return PROJECTS_DIR / project_id / "topics" / topic_id

    # ── Listing ────────────────────────────────────────────────────────────────

    @staticmethod
    def list_topics(project_id: str) -> List[Dict]:
        return TopicManager._load_index(project_id)

    @staticmethod
    def get_topic_meta(project_id: str, topic_id: str) -> Optional[Dict]:
        for t in TopicManager._load_index(project_id):
            if t["id"] == topic_id:
                return t
        return None

    # ── Load labels ────────────────────────────────────────────────────────────

    @staticmethod
    def load_labels(project_id: str, topic_id: str) -> pd.DataFrame:
        """Return DataFrame with columns [doc_idx, cluster_id]."""
        return pd.read_parquet(TopicManager.topic_dir(project_id, topic_id) / "labels.parquet")

    @staticmethod
    def load_cluster_info(project_id: str, topic_id: str) -> Dict:
        with open(TopicManager.topic_dir(project_id, topic_id) / "cluster_info.json") as f:
            return json.load(f)

    # ── Compute (clustering) ───────────────────────────────────────────────────

    @staticmethod
    def compute_clustering(
        project_id: str,
        emb_id: str,
        name: str,
        method: str,
        dim_params: Dict,
        cluster_params: Dict,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """
        Run clustering pipeline and persist results.
        Returns the new topic_id.
        """
        from src.topics.clustering import run_clustering

        if progress_cb:
            progress_cb(0.02, "Loading embedding…")

        matrix = EmbeddingManager.load_matrix(project_id, emb_id)
        project_meta = ProjectManager.get_project(project_id)
        df = ProjectManager.load_data(project_id)
        texts, _ = prepare_corpus(df, project_meta["text_cols"], project_meta.get("id_col"))

        _, _, labels = run_clustering(matrix, method, dim_params, cluster_params, progress_cb)

        if progress_cb:
            progress_cb(0.85, "Computing c-TF-IDF…")

        ctfidf = compute_ctfidf(texts, labels.tolist(), top_n=CTFIDF_TOP_N_TERMS)

        topic_id = TopicManager._persist(
            project_id=project_id,
            name=name,
            kind="clustering",
            method=method,
            emb_id=emb_id,
            labels=labels,
            texts=texts,
            ctfidf=ctfidf,
            extra_meta={"dim_params": dim_params, "cluster_params": cluster_params},
        )

        if progress_cb:
            progress_cb(1.0, "Clustering saved.")

        return topic_id

    # ── Compute (LDA) ─────────────────────────────────────────────────────────

    @staticmethod
    def compute_lda(
        project_id: str,
        name: str,
        lda_params: Dict,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """
        Fit LDA and persist results. Returns the new topic_id.
        """
        from src.topics.lda_model import run_lda, lda_labels

        project_meta = ProjectManager.get_project(project_id)
        df = ProjectManager.load_data(project_id)
        texts, _ = prepare_corpus(df, project_meta["text_cols"], project_meta.get("id_col"))

        doc_topic, _ = run_lda(texts, **lda_params, progress_cb=progress_cb)
        labels = lda_labels(doc_topic)

        if progress_cb:
            progress_cb(0.9, "Computing c-TF-IDF…")

        ctfidf = compute_ctfidf(texts, labels.tolist(), top_n=CTFIDF_TOP_N_TERMS)

        topic_id = TopicManager._persist(
            project_id=project_id,
            name=name,
            kind="lda",
            method="LDA",
            emb_id=None,
            labels=labels,
            texts=texts,
            ctfidf=ctfidf,
            extra_meta={"lda_params": lda_params},
        )

        if progress_cb:
            progress_cb(1.0, "LDA saved.")

        return topic_id

    # ── Internal persist ───────────────────────────────────────────────────────

    @staticmethod
    def _persist(
        project_id: str,
        name: str,
        kind: str,
        method: str,
        emb_id: Optional[str],
        labels: np.ndarray,
        texts: List[str],
        ctfidf: Dict,
        extra_meta: Dict,
        cluster_info_override: Optional[Dict] = None,
    ) -> str:
        topic_id = str(uuid.uuid4())
        t_dir = TopicManager.topic_dir(project_id, topic_id)
        t_dir.mkdir(parents=True)
        (t_dir / "robustness").mkdir()

        # Labels
        pd.DataFrame({
            "doc_idx": np.arange(len(labels), dtype=np.int32),
            "cluster_id": labels.astype(np.int32),
        }).to_parquet(t_dir / "labels.parquet", index=False)

        # Cluster info
        if cluster_info_override is not None:
            cluster_info = cluster_info_override
        else:
            unique = sorted(set(labels.tolist()))
            cluster_info = {}
            for cid in unique:
                top_terms = ctfidf.get(cid, [])
                doc_indices = [int(i) for i in np.where(labels == cid)[0]]
                cluster_info[str(cid)] = {
                    "top_terms": top_terms,
                    "n_docs": len(doc_indices),
                    "top_doc_indices": doc_indices[:5],
                }

        with open(t_dir / "cluster_info.json", "w") as f:
            json.dump(cluster_info, f, indent=2)

        # Metadata
        n_clusters = len([k for k in cluster_info if int(k) >= 0])
        metadata = {
            "id": topic_id,
            "name": name,
            "kind": kind,
            "method": method,
            "emb_id": emb_id,
            "n_clusters": n_clusters,
            "n_noise": int((labels == -1).sum()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            **extra_meta,
        }
        with open(t_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Update project index
        index = TopicManager._load_index(project_id)
        metadata["name"] = _unique_name([t["name"] for t in index], metadata["name"])
        index.append(metadata)
        TopicManager._save_index(project_id, index)

        return topic_id

    # ── Robustness ─────────────────────────────────────────────────────────────

    @staticmethod
    def compute_robustness(
        project_id: str,
        topic_id: str,
        n_splits: int = 5,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """Run K-fold robustness and save results. Returns robustness_id."""
        from src.topics.robustness import evaluate_robustness

        topic_meta = TopicManager.get_topic_meta(project_id, topic_id)
        if topic_meta is None:
            raise ValueError(f"Topic {topic_id} not found.")

        labels_df = TopicManager.load_labels(project_id, topic_id)
        labels = labels_df["cluster_id"].values

        matrix = EmbeddingManager.load_matrix(project_id, topic_meta["emb_id"])

        result = evaluate_robustness(
            matrix=matrix,
            labels=labels,
            method=topic_meta["method"],
            dim_params=topic_meta.get("dim_params", {}),
            cluster_params=topic_meta.get("cluster_params", {}),
            n_splits=n_splits,
            progress_cb=progress_cb,
        )

        rob_id = str(uuid.uuid4())
        rob_path = TopicManager.topic_dir(project_id, topic_id) / "robustness" / f"{rob_id}.json"
        result["id"] = rob_id
        result["created_at"] = datetime.now(timezone.utc).isoformat()
        with open(rob_path, "w") as f:
            json.dump(result, f, indent=2)

        return rob_id

    @staticmethod
    def compute_multi_run_robustness(
        project_id: str,
        topic_id: str,
        n_runs: int = 5,
        progress_cb: Optional[Callable] = None,
    ) -> str:
        """Run multi-run robustness evaluation and save results. Returns robustness_id."""
        from src.topics.robustness import evaluate_multi_run

        topic_meta = TopicManager.get_topic_meta(project_id, topic_id)
        if topic_meta is None:
            raise ValueError(f"Topic {topic_id} not found.")

        kind = topic_meta.get("kind")
        matrix = None
        texts = None

        if kind == "clustering":
            matrix = EmbeddingManager.load_matrix(project_id, topic_meta["emb_id"])
        elif kind == "lda":
            project_meta = ProjectManager.get_project(project_id)
            df = ProjectManager.load_data(project_id)
            texts, _ = prepare_corpus(df, project_meta["text_cols"], project_meta.get("id_col"))

        result = evaluate_multi_run(
            topic_meta=topic_meta,
            n_runs=n_runs,
            matrix=matrix,
            texts=texts,
            progress_cb=progress_cb,
        )

        rob_id = str(uuid.uuid4())
        rob_path = TopicManager.topic_dir(project_id, topic_id) / "robustness" / f"{rob_id}.json"
        result["id"] = rob_id
        result["created_at"] = datetime.now(timezone.utc).isoformat()
        with open(rob_path, "w") as f:
            json.dump(result, f, indent=2)

        return rob_id

    @staticmethod
    def list_robustness(project_id: str, topic_id: str) -> List[Dict]:
        rob_dir = TopicManager.topic_dir(project_id, topic_id) / "robustness"
        results = []
        for p in sorted(rob_dir.glob("*.json")):
            with open(p) as f:
                results.append(json.load(f))
        return results

    # ── Quality ────────────────────────────────────────────────────────────────

    @staticmethod
    def load_quality(project_id: str, topic_id: str) -> Optional[Dict]:
        p = TopicManager.topic_dir(project_id, topic_id) / "quality.json"
        if not p.exists():
            return None
        with open(p) as f:
            return json.load(f)

    @staticmethod
    def save_quality(project_id: str, topic_id: str, metrics: Dict) -> None:
        p = TopicManager.topic_dir(project_id, topic_id) / "quality.json"
        with open(p, "w") as f:
            json.dump(metrics, f, indent=2)

    # ── Rename / Delete ────────────────────────────────────────────────────────

    @staticmethod
    def rename(project_id: str, topic_id: str, new_name: str) -> None:
        index = TopicManager._load_index(project_id)
        for t in index:
            if t["id"] == topic_id:
                t["name"] = new_name
                break
        TopicManager._save_index(project_id, index)
        # Also update per-topic metadata.json
        meta_path = TopicManager.topic_dir(project_id, topic_id) / "metadata.json"
        if meta_path.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            meta["name"] = new_name
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)

    @staticmethod
    def delete(project_id: str, topic_id: str) -> None:
        t_dir = TopicManager.topic_dir(project_id, topic_id)
        if t_dir.exists():
            shutil.rmtree(t_dir)
        index = [t for t in TopicManager._load_index(project_id) if t["id"] != topic_id]
        TopicManager._save_index(project_id, index)
