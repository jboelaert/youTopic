"""
c-TF-IDF: class-based TF-IDF for cluster term representation.

Formula:  score(t, c) = log((n_docs+1) / (df(t)+1)) * tf(t, c) / sum_t(tf(t, c))

where:
  tf(t, c)  = frequency of term t in class c (all docs concatenated)
  df(t)     = number of *documents* (not clusters) containing term t
  n_docs    = total number of documents

Using document-level frequency for IDF means stopwords (which appear in nearly
every document) get IDF ≈ 0, regardless of cluster sizes.  This avoids the
artefact where a stopword absent from one tiny cluster gets an inflated IDF
and appears as a top term in other large clusters.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def compute_ctfidf(
    texts: List[str],
    labels: List[int],
    top_n: int = 10,
    max_features: int = 20_000,
    min_df: int = 1,
) -> Dict[int, List[Tuple[str, float]]]:
    """
    Compute c-TF-IDF for each cluster label.

    Parameters
    ----------
    texts   : list of document strings (length = n_docs)
    labels  : cluster assignment per document (-1 = noise / outlier)
    top_n   : number of top terms to return per cluster
    max_features : vocabulary cap for CountVectorizer

    Returns
    -------
    dict mapping cluster_id → [(term, score), …] sorted desc by score
    """
    unique_labels = sorted(set(labels))
    # Build one "super-document" per cluster
    cluster_texts: Dict[int, str] = {}
    for lbl in unique_labels:
        docs = [texts[i] for i, l in enumerate(labels) if l == lbl]
        cluster_texts[lbl] = " ".join(docs)

    cluster_ids = sorted(cluster_texts.keys())
    corpus = [cluster_texts[c] for c in cluster_ids]

    # Fit CountVectorizer on all cluster super-documents
    vec = CountVectorizer(max_features=max_features, min_df=min_df)
    tf_matrix = vec.fit_transform(corpus).toarray().astype(np.float64)  # (n_clusters, vocab)
    vocab = np.array(vec.get_feature_names_out())

    # Normalized TF per class
    words_per_class = tf_matrix.sum(axis=1)  # shape (n_clusters,)
    tf_norm = tf_matrix / (words_per_class[:, None] + 1e-9)

    # IDF: document-level frequency (number of *documents* containing each term)
    # → stopwords present in nearly all docs get IDF ≈ 0, independent of cluster sizes
    doc_vec = CountVectorizer(vocabulary=vec.vocabulary_)
    doc_bin = doc_vec.transform(texts)                             # (n_docs, vocab), sparse
    doc_df = np.asarray((doc_bin > 0).sum(axis=0)).ravel().astype(np.float64)  # shape (vocab,)
    n_docs = float(len(texts))
    idf = np.log((n_docs + 1) / (doc_df + 1))                     # shape (vocab,)

    # c-TF-IDF scores
    ctfidf = tf_norm * idf  # (n_clusters, vocab)

    result: Dict[int, List[Tuple[str, float]]] = {}
    for i, cid in enumerate(cluster_ids):
        scores = ctfidf[i]
        top_idx = np.argsort(scores)[::-1][:top_n]
        result[cid] = [(vocab[j], float(scores[j])) for j in top_idx if scores[j] > 0]

    return result
