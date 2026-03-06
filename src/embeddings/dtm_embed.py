"""
Count / TF-IDF document-term matrix embeddings via scikit-learn.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.sparse import issparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def encode(
    texts: List[str],
    method: str = "tfidf",
    max_features: int = 10_000,
    min_df: int = 2,
    max_df: float = 0.95,
    ngram_range: Tuple[int, int] = (1, 1),
    sublinear_tf: bool = True,
    progress_cb: Optional[Callable] = None,
) -> np.ndarray:
    """
    Build a document-term matrix.

    *method*: "tfidf" (default) or "count".
    Returns a dense float32 array of shape (n_docs, n_features).
    """
    if progress_cb:
        progress_cb(0.1, f"Building {method.upper()} matrix…")

    if method == "tfidf":
        vec = TfidfVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            sublinear_tf=sublinear_tf,
        )
    else:
        vec = CountVectorizer(
            max_features=max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
        )

    X = vec.fit_transform(texts)

    if progress_cb:
        progress_cb(0.9, "Converting to dense array…")

    if issparse(X):
        X = X.toarray()

    if progress_cb:
        progress_cb(1.0, "Done.")

    return X.astype(np.float32)
