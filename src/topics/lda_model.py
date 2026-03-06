"""
LDA topic modelling via Gensim LdaModel.

Works directly on raw texts (builds its own Dictionary + BoW corpus).
Supports named alpha/eta presets: "asymmetric", "symmetric", "auto".
"""
from __future__ import annotations

from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from gensim.corpora import Dictionary
from gensim.models import LdaModel


def run_lda(
    texts: List[str],
    n_topics: int = 10,
    passes: int = 10,
    iterations: int = 100,
    alpha: Union[str, float] = "asymmetric",
    eta: Union[str, float] = "auto",
    no_below: int = 2,
    no_above: float = 0.95,
    keep_n: int = 10_000,
    random_state: Optional[int] = None,
    progress_cb: Optional[Callable] = None,
) -> Tuple[np.ndarray, LdaModel]:
    """
    Fit LDA and return (doc_topic_matrix, lda_model).

    doc_topic_matrix : shape (n_docs, n_topics), float32 probabilities
    lda_model        : fitted Gensim LdaModel (caller may discard)
    """
    if progress_cb:
        progress_cb(0.05, "Building dictionary…")

    tokenized = [text.lower().split() for text in texts]
    dictionary = Dictionary(tokenized)
    dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=keep_n)
    corpus = [dictionary.doc2bow(tok) for tok in tokenized]

    if progress_cb:
        progress_cb(0.2, "Fitting LDA…")

    lda = LdaModel(
        corpus,
        num_topics=n_topics,
        id2word=dictionary,
        alpha=alpha,
        eta=eta,
        passes=passes,
        iterations=iterations,
        random_state=random_state,
    )

    # Build dense doc-topic matrix
    doc_topic = np.zeros((len(corpus), n_topics), dtype=np.float32)
    for i, bow in enumerate(corpus):
        for topic_id, prob in lda.get_document_topics(bow, minimum_probability=0):
            doc_topic[i, topic_id] = prob

    if progress_cb:
        progress_cb(1.0, "LDA complete.")

    return doc_topic, lda


def lda_labels(doc_topic_matrix: np.ndarray) -> np.ndarray:
    """Assign each document to its highest-probability topic."""
    return np.argmax(doc_topic_matrix, axis=1).astype(np.int32)
