"""
Sentence-transformers encoding + HuggingFace model management.

Models are stored in <app_dir>/models/sentence_transformers/
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from src.config import ST_MODELS_DIR


def list_local_models() -> List[str]:
    """Return names of locally cached sentence-transformer models."""
    return [p.name for p in ST_MODELS_DIR.iterdir() if p.is_dir()] if ST_MODELS_DIR.exists() else []


def download_model(model_name: str, progress_cb: Optional[Callable] = None) -> Path:
    """
    Download a sentence-transformers model to ST_MODELS_DIR via snapshot_download.
    Returns the local model path.
    """
    from huggingface_hub import snapshot_download

    local_path = ST_MODELS_DIR / model_name.replace("/", "__")
    if local_path.exists():
        return local_path

    if progress_cb:
        progress_cb(0.1, f"Downloading {model_name}…")

    snapshot_download(repo_id=model_name, local_dir=str(local_path))

    if progress_cb:
        progress_cb(1.0, "Download complete.")

    return local_path


def delete_model(model_name: str) -> None:
    """Delete a locally cached model."""
    import shutil
    local_path = ST_MODELS_DIR / model_name.replace("/", "__")
    if local_path.exists():
        shutil.rmtree(local_path)


def encode(
    texts: List[str],
    model_name: str,
    batch_size: int = 32,
    task: Optional[str] = None,
    progress_cb: Optional[Callable] = None,
) -> np.ndarray:
    """
    Encode *texts* with a sentence-transformers model.

    *model_name* can be a HuggingFace model id or a local path segment
    as stored under ST_MODELS_DIR.
    """
    from sentence_transformers import SentenceTransformer

    local_path = ST_MODELS_DIR / model_name.replace("/", "__")
    load_path = str(local_path) if local_path.exists() else model_name

    if progress_cb:
        progress_cb(0.05, f"Loading model {model_name}…")

    model = SentenceTransformer(load_path, trust_remote_code=True)

    n = len(texts)
    embeddings_list = []
    for i in range(0, n, batch_size):
        batch = texts[i: i + batch_size]
        encode_kwargs = {"show_progress_bar": False, "convert_to_numpy": True}
        if task:
            encode_kwargs["task"] = task
        emb = model.encode(batch, **encode_kwargs)
        embeddings_list.append(emb)
        if progress_cb:
            frac = 0.05 + 0.95 * min(i + batch_size, n) / n
            keep_going = progress_cb(frac, f"Encoding {min(i + batch_size, n)}/{n}…")
            if not keep_going:
                raise RuntimeError("Job cancelled.")

    return np.vstack(embeddings_list)


# Popular default models to suggest in the UI
SUGGESTED_MODELS = [
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "sentence-transformers/LaBSE",
]
