"""
Topic model quality metrics: C_v coherence, NPMI coherence, topic diversity.

All metrics operate on the top words per topic as stored in cluster_info.json.
Coherence is computed with Gensim's CoherenceModel over a simple
whitespace-tokenised corpus.  Noise clusters (-1) are excluded.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np


def compute_quality(
    tokenized_texts: List[List[str]],
    top_words_per_topic: List[List[str]],
) -> Dict:
    """
    Compute C_v coherence, NPMI coherence, and topic diversity for one model.

    *tokenized_texts*: list of lowercased, whitespace-split documents.
    *top_words_per_topic*: list of word lists (one per topic, noise excluded).

    Returns {"cv": float, "npmi": float, "diversity": float}.
    """
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel

    if not top_words_per_topic:
        return {"cv": float("nan"), "npmi": float("nan"), "diversity": float("nan")}

    # Topic diversity: fraction of unique words across all top-word lists
    all_words = [w for words in top_words_per_topic for w in words]
    diversity = len(set(all_words)) / len(all_words) if all_words else float("nan")

    dictionary = Dictionary(tokenized_texts)
    cv = npmi = float("nan")

    try:
        cv = float(CoherenceModel(
            topics=top_words_per_topic,
            texts=tokenized_texts,
            dictionary=dictionary,
            coherence="c_v",
        ).get_coherence())
    except Exception:
        pass

    try:
        npmi = float(CoherenceModel(
            topics=top_words_per_topic,
            texts=tokenized_texts,
            dictionary=dictionary,
            coherence="c_npmi",
        ).get_coherence())
    except Exception:
        pass

    return {"cv": cv, "npmi": npmi, "diversity": float(diversity)}


def compute_project_quality(
    project_id: str,
    topic_ids: List[str],
    progress_cb: Optional[Callable] = None,
) -> Dict[str, Dict]:
    """
    Compute quality metrics for *topic_ids* in *project_id*.

    Texts are loaded and tokenised once; cluster_info is loaded per model.
    Returns {topic_id: {"cv": ..., "npmi": ..., "diversity": ...}}.
    """
    from src.project.manager import ProjectManager
    from src.project.data import prepare_corpus
    from src.topics.manager import TopicManager

    project_meta = ProjectManager.get_project(project_id)
    df = ProjectManager.load_data(project_id)
    texts, _ = prepare_corpus(df, project_meta["text_cols"], project_meta.get("id_col"))
    tokenized = [t.lower().split() for t in texts]

    results: Dict[str, Dict] = {}
    n = len(topic_ids)
    for i, tid in enumerate(topic_ids):
        if progress_cb:
            keep = progress_cb(i / n, f"Model {i + 1}/{n}…")
            if not keep:
                raise RuntimeError("Job cancelled.")
        try:
            cluster_info = TopicManager.load_cluster_info(project_id, tid)
            top_words = [
                [w for w, _ in info.get("top_terms", [])]
                for cid_str, info in cluster_info.items()
                if int(cid_str) != -1 and info.get("top_terms")
            ]
            metrics = compute_quality(tokenized, top_words)
            TopicManager.save_quality(project_id, tid, metrics)
            results[tid] = metrics
        except Exception:
            results[tid] = {"cv": float("nan"), "npmi": float("nan"), "diversity": float("nan")}

    if progress_cb:
        progress_cb(1.0, "Quality metrics computed.")

    return results
