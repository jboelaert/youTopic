"""
Robustness evaluation via K-fold cross-validation.

Strategy:
  - Split document indices into K folds (no fixed seed → stochastic).
  - For each fold, train on K-1 folds and predict on the held-out fold.
  - Use UMAP.transform() for OOS projection and HDBScan.approximate_predict()
    (or predict() for other methods).
  - Report AMI and ARI between the fold's held-out labels and the
    labels produced when that fold was part of training.

The reference labels come from a previously computed topic result.
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional

import numpy as np
from sklearn.model_selection import KFold


def evaluate_robustness(
    matrix: np.ndarray,
    labels: np.ndarray,
    method: str,
    dim_params: Dict,
    cluster_params: Dict,
    n_splits: int = 5,
    progress_cb: Optional[Callable] = None,
) -> Dict:
    """
    Run K-fold robustness evaluation.

    Returns a dict with per-fold and aggregate AMI / ARI scores.
    """
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    from src.topics.clustering import (
        _ensure_umap_ready,
        reduce_for_clustering,
        cluster_hdbscan,
        cluster_kmedoids,
        cluster_hierarchical,
    )

    dim_method = dim_params.get("dim_method", "UMAP")
    if dim_method == "UMAP":
        _ensure_umap_ready(progress_cb, frac=0.0)

    if dim_method == "t-SNE":
        raise ValueError(
            "t-SNE does not support out-of-sample projection. "
            "Use UMAP or PCA pre-reduction for robustness evaluation."
        )

    n = len(labels)
    kf = KFold(n_splits=n_splits, shuffle=True)  # No fixed seed → stochastic

    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(np.arange(n))):
        if progress_cb:
            frac = fold_idx / n_splits
            keep = progress_cb(frac, f"Fold {fold_idx + 1}/{n_splits}…")
            if not keep:
                raise RuntimeError("Job cancelled.")

        train_matrix = matrix[train_idx]
        test_matrix = matrix[test_idx]
        train_ref = labels[train_idx]
        test_ref = labels[test_idx]

        # Fit dim reduction on train split
        dim_model, train_reduced = reduce_for_clustering(
            train_matrix,
            dim_method=dim_method,
            n_components=dim_params.get("n_components", 5),
            n_neighbors=dim_params.get("n_neighbors", 15),
            min_dist=dim_params.get("min_dist", 0.0),
            metric=dim_params.get("metric", "cosine"),
            perplexity=dim_params.get("perplexity", 30),
            max_iter=dim_params.get("max_iter", 1000),
            random_state=None,  # No fixed seed
        )

        # Project test split OOS (UMAP and PCA both support .transform())
        test_reduced = dim_model.transform(test_matrix)

        # Cluster train split
        if method == "HDBScan":
            cluster_model, train_labels = cluster_hdbscan(train_reduced, **cluster_params)
            # Approximate predict for test
            test_labels, _ = hdbscan_predict(cluster_model, test_reduced)
        elif method == "K-Medoids":
            cluster_model, train_labels = cluster_kmedoids(train_reduced, **cluster_params)
            test_labels = cluster_model.predict(test_reduced)
        elif method == "Hierarchical":
            # Hierarchical has no predict → use nearest centroid
            cluster_model, train_labels = cluster_hierarchical(train_reduced, **cluster_params)
            test_labels = _nearest_centroid_predict(train_reduced, train_labels, test_reduced)
        else:
            raise ValueError(f"Unsupported method for robustness: {method}")

        # Filter noise (-1) docs for AMI/ARI computation
        mask_train = train_ref != -1
        mask_test = test_ref != -1

        ami_train = adjusted_mutual_info_score(train_ref[mask_train], train_labels[mask_train]) if mask_train.any() else float("nan")
        ari_train = adjusted_rand_score(train_ref[mask_train], train_labels[mask_train]) if mask_train.any() else float("nan")
        ami_test = adjusted_mutual_info_score(test_ref[mask_test], test_labels[mask_test]) if mask_test.any() else float("nan")
        ari_test = adjusted_rand_score(test_ref[mask_test], test_labels[mask_test]) if mask_test.any() else float("nan")

        fold_results.append({
            "fold": fold_idx + 1,
            "ami_train": ami_train,
            "ari_train": ari_train,
            "ami_test": ami_test,
            "ari_test": ari_test,
        })

    if progress_cb:
        progress_cb(1.0, "Robustness evaluation complete.")

    # Aggregate (ignore NaN)
    ami_vals = [r["ami_test"] for r in fold_results if not np.isnan(r["ami_test"])]
    ari_vals = [r["ari_test"] for r in fold_results if not np.isnan(r["ari_test"])]

    return {
        "n_splits": n_splits,
        "folds": fold_results,
        "mean_ami": float(np.mean(ami_vals)) if ami_vals else float("nan"),
        "std_ami": float(np.std(ami_vals)) if ami_vals else float("nan"),
        "mean_ari": float(np.mean(ari_vals)) if ari_vals else float("nan"),
        "std_ari": float(np.std(ari_vals)) if ari_vals else float("nan"),
    }


def evaluate_multi_run(
    topic_meta: Dict,
    n_runs: int = 5,
    matrix: Optional[np.ndarray] = None,
    texts: Optional[List] = None,
    progress_cb: Optional[Callable] = None,
) -> Dict:
    """
    Run the topic model *n_runs* times with different random seeds and
    compare all pairs of runs via AMI / ARI.

    *matrix* is required for clustering models; *texts* for LDA.
    Returns a dict with per-pair scores and aggregate statistics.
    """
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

    kind = topic_meta.get("kind")
    all_labels: List[np.ndarray] = []

    if kind == "clustering":
        from src.topics.clustering import run_clustering, _ensure_umap_ready

        method = topic_meta["method"]
        dim_params = {**topic_meta.get("dim_params", {}), "random_state": None}
        cluster_params = topic_meta.get("cluster_params", {})

        if dim_params.get("dim_method", "UMAP") == "UMAP":
            _ensure_umap_ready(progress_cb, frac=0.0)

        for i in range(n_runs):
            if progress_cb:
                keep = progress_cb(i / n_runs, f"Run {i + 1}/{n_runs}…")
                if not keep:
                    raise RuntimeError("Job cancelled.")
            _, _, labels = run_clustering(matrix, method, dim_params, cluster_params)
            all_labels.append(labels)

    elif kind == "lda":
        from src.topics.lda_model import run_lda, lda_labels

        lda_params = {**topic_meta.get("lda_params", {}), "random_state": None}

        for i in range(n_runs):
            if progress_cb:
                keep = progress_cb(i / n_runs, f"Run {i + 1}/{n_runs}…")
                if not keep:
                    raise RuntimeError("Job cancelled.")
            doc_topic, _ = run_lda(texts, **lda_params)
            all_labels.append(lda_labels(doc_topic))

    else:
        raise ValueError(f"Unsupported kind for multi-run robustness: {kind!r}")

    if progress_cb:
        progress_cb(1.0, "Computing pairwise scores…")

    pairs = []
    for i in range(n_runs):
        for j in range(i + 1, n_runs):
            la, lb = all_labels[i], all_labels[j]
            mask = (la != -1) & (lb != -1)
            if mask.sum() < 2:
                pairs.append({"run_i": i, "run_j": j, "ami": float("nan"), "ari": float("nan")})
                continue
            pairs.append({
                "run_i": i,
                "run_j": j,
                "ami": float(adjusted_mutual_info_score(la[mask], lb[mask])),
                "ari": float(adjusted_rand_score(la[mask], lb[mask])),
            })

    ami_vals = [p["ami"] for p in pairs if not np.isnan(p["ami"])]
    ari_vals = [p["ari"] for p in pairs if not np.isnan(p["ari"])]

    return {
        "type": "multi_run",
        "n_runs": n_runs,
        "pairs": pairs,
        "mean_ami": float(np.mean(ami_vals)) if ami_vals else float("nan"),
        "std_ami": float(np.std(ami_vals)) if ami_vals else float("nan"),
        "mean_ari": float(np.mean(ari_vals)) if ari_vals else float("nan"),
        "std_ari": float(np.std(ari_vals)) if ari_vals else float("nan"),
    }


def hdbscan_predict(model, X: np.ndarray):
    """Wrapper around hdbscan approximate_predict."""
    import hdbscan
    labels, probs = hdbscan.approximate_predict(model, X)
    return labels, probs


def _nearest_centroid_predict(
    train_reduced: np.ndarray,
    train_labels: np.ndarray,
    test_reduced: np.ndarray,
) -> np.ndarray:
    """Assign test points to the nearest cluster centroid (Euclidean)."""
    unique = np.unique(train_labels)
    centroids = np.array([train_reduced[train_labels == lbl].mean(axis=0) for lbl in unique])
    dists = np.linalg.norm(test_reduced[:, None, :] - centroids[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    return unique[nearest]
