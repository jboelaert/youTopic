"""
Dimensionality reduction + clustering algorithms.

Supported clustering methods: HDBScan, K-Medoids, Hierarchical
The clustering is performed on a low-dimensional UMAP projection of the embedding
(separate from the visualization UMAP) to improve cluster quality.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

# ── UMAP warm-up ────────────────────────────────────────────────────────────────
# UMAP triggers numba JIT compilation on its first fit_transform call, which can
# take 20-60 s.  Running a tiny fit on the first call of the session pre-compiles
# everything so subsequent real runs are fast.

_UMAP_WARMED_UP = False


def _ensure_umap_ready(progress_cb=None, frac: float = 0.0) -> None:
    """Warm up UMAP's numba JIT on first use, with a progress message."""
    global _UMAP_WARMED_UP
    if _UMAP_WARMED_UP:
        return
    if progress_cb:
        progress_cb(frac, "Initializing UMAP (first run, compiling — please wait)…")
    import umap
    rng = np.random.default_rng(0)
    umap.UMAP(n_components=2, n_neighbors=5, random_state=0).fit_transform(
        rng.random((50, 10)).astype(np.float32)
    )
    _UMAP_WARMED_UP = True


def reduce_for_clustering(
    matrix: np.ndarray,
    dim_method: str = "UMAP",
    n_components: int = 5,
    n_neighbors: int = 15,
    min_dist: float = 0.0,
    metric: str = "cosine",
    perplexity: float = 30,
    max_iter: int = 1000,
    random_state: Optional[int] = None,
) -> Tuple[object, np.ndarray]:
    """
    Dimensionality reduction for clustering pre-processing.

    Supports UMAP, t-SNE, and PCA. Returns (model, reduced_matrix).
    UMAP and PCA models support out-of-sample transform(); t-SNE does not.
    """
    if dim_method == "UMAP":
        import umap
        reducer = umap.UMAP(
            n_components=n_components,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            metric=metric,
            random_state=random_state,
        )
    elif dim_method == "t-SNE":
        from sklearn.manifold import TSNE
        reducer = TSNE(
            n_components=n_components,
            perplexity=perplexity,
            max_iter=max_iter,
            metric=metric,
            random_state=random_state,
        )
    elif dim_method == "PCA":
        from sklearn.decomposition import PCA
        reducer = PCA(n_components=n_components, random_state=random_state)
    else:
        raise ValueError(f"Unknown pre-reduction method: {dim_method}")

    reduced = reducer.fit_transform(matrix)
    return reducer, reduced


def cluster_hdbscan(
    reduced: np.ndarray,
    min_cluster_size: int = 10,
    min_samples: int = 5,
    metric: str = "euclidean",
) -> Tuple[object, np.ndarray]:
    """
    Run HDBScan. Returns (model, labels) where labels[i] = -1 for noise.
    """
    import hdbscan
    model = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric=metric,
        prediction_data=True,  # needed for approximate_predict
    )
    labels = model.fit_predict(reduced)
    return model, labels


class _KMedoids:
    """
    K-Medoids via Voronoi iteration (no sklearn_extra dependency).

    Uses the same alternating-assignment strategy for both 'alternate' and
    'pam' method values so the public API stays compatible.
    After fit_predict(), exposes cluster_centers_ for predict().
    """

    def __init__(self, n_clusters=8, metric="euclidean", method="alternate", random_state=None):
        self.n_clusters = n_clusters
        self.metric = metric
        self.method = method
        self.random_state = random_state
        self.cluster_centers_: Optional[np.ndarray] = None

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(X, metric=self.metric)
        n = len(D)
        rng = np.random.default_rng(self.random_state)
        medoids = rng.choice(n, self.n_clusters, replace=False)
        for _ in range(300):
            labels = np.argmin(D[:, medoids], axis=1)
            new_medoids = medoids.copy()
            for k in range(self.n_clusters):
                pts = np.where(labels == k)[0]
                if len(pts) == 0:
                    continue
                sub_D = D[np.ix_(pts, pts)]
                new_medoids[k] = pts[np.argmin(sub_D.sum(axis=1))]
            if np.all(new_medoids == medoids):
                break
            medoids = new_medoids
        self.cluster_centers_ = X[medoids]
        return np.argmin(D[:, medoids], axis=1).astype(np.int32)

    def predict(self, X: np.ndarray) -> np.ndarray:
        from sklearn.metrics import pairwise_distances
        D = pairwise_distances(X, self.cluster_centers_, metric=self.metric)
        return np.argmin(D, axis=1).astype(np.int32)


def cluster_kmedoids(
    reduced: np.ndarray,
    n_clusters: int = 10,
    metric: str = "euclidean",
    method: str = "pam",
    random_state: Optional[int] = None,
) -> Tuple[object, np.ndarray]:
    """Run K-Medoids. Returns (model, labels)."""
    model = _KMedoids(n_clusters=n_clusters, metric=metric, method=method, random_state=random_state)
    labels = model.fit_predict(reduced)
    return model, labels


def cluster_hierarchical(
    reduced: np.ndarray,
    n_clusters: int = 10,
    linkage: str = "ward",
    metric: str = "euclidean",
) -> Tuple[object, np.ndarray]:
    """Run Agglomerative Clustering. Returns (model, labels)."""
    from sklearn.cluster import AgglomerativeClustering
    # ward linkage only supports euclidean
    if linkage == "ward":
        metric = "euclidean"
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
    )
    labels = model.fit_predict(reduced)
    return model, labels


def run_clustering(
    matrix: np.ndarray,
    method: str,
    dim_params: Dict,
    cluster_params: Dict,
    progress_cb: Optional[Callable] = None,
) -> Tuple[object, object, np.ndarray]:
    """
    Full pipeline: UMAP reduction → clustering.

    Returns (umap_model, cluster_model, labels).
    """
    dim_method = dim_params.get("dim_method", "UMAP")
    if dim_method == "UMAP":
        _ensure_umap_ready(progress_cb, frac=0.05)

    if progress_cb:
        progress_cb(0.05, "Reducing dimensions for clustering…")

    umap_model, reduced = reduce_for_clustering(
        matrix,
        dim_method=dim_params.get("dim_method", "UMAP"),
        n_components=dim_params.get("n_components", 5),
        n_neighbors=dim_params.get("n_neighbors", 15),
        min_dist=dim_params.get("min_dist", 0.0),
        metric=dim_params.get("metric", "cosine"),
        perplexity=dim_params.get("perplexity", 30),
        max_iter=dim_params.get("max_iter", 1000),
        random_state=dim_params.get("random_state", None),
    )

    if progress_cb:
        progress_cb(0.6, f"Running {method} clustering…")

    if method == "HDBScan":
        cluster_model, labels = cluster_hdbscan(reduced, **cluster_params)
    elif method == "K-Medoids":
        cluster_model, labels = cluster_kmedoids(reduced, **cluster_params)
    elif method == "Hierarchical":
        cluster_model, labels = cluster_hierarchical(reduced, **cluster_params)
    else:
        raise ValueError(f"Unknown clustering method: {method}")

    if progress_cb:
        progress_cb(0.95, "Clustering complete.")

    return umap_model, cluster_model, labels
