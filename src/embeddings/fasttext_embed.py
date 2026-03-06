"""
FastText encoding + official model downloads (157 languages).

Models are stored as <app_dir>/models/fasttext/cc.<lang>.300.bin
"""
from __future__ import annotations

import gzip
import shutil
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

import numpy as np

from src.config import FASTTEXT_BASE_URL, FASTTEXT_LANGUAGES, FASTTEXT_MODELS_DIR


def model_path(lang: str) -> Path:
    return FASTTEXT_MODELS_DIR / f"cc.{lang}.300.bin"


def is_downloaded(lang: str) -> bool:
    return model_path(lang).exists()


def list_downloaded_languages() -> List[str]:
    langs = []
    for f in FASTTEXT_MODELS_DIR.glob("cc.*.300.bin"):
        parts = f.stem.split(".")
        if len(parts) == 3:
            langs.append(parts[1])
    return sorted(langs)


def list_custom_models() -> List[str]:
    """Return names of custom fastText models in FASTTEXT_MODELS_DIR.

    Includes regular .bin files and symlinks (whose link name may lack the
    .bin extension).  Excludes official language models (cc.<lang>.300.bin).
    """
    if not FASTTEXT_MODELS_DIR.exists():
        return []
    custom = []
    for f in FASTTEXT_MODELS_DIR.iterdir():
        if f.is_symlink():
            if not f.is_file():   # broken symlink or symlink to directory
                continue
        elif f.suffix.lower() != ".bin" or not f.is_file():
            continue
        # Exclude official cc.<lang>.300.bin models
        parts = f.stem.split(".")
        if len(parts) == 3 and parts[0] == "cc" and parts[2] == "300":
            continue
        custom.append(f.name)
    return sorted(custom)


def download_model(lang: str, progress_cb: Optional[Callable] = None) -> Path:
    """
    Download the fastText model for *lang* from fbaipublicfiles.
    Saves the uncompressed .bin file to FASTTEXT_MODELS_DIR.
    Returns the .bin path.
    """
    if lang not in FASTTEXT_LANGUAGES:
        raise ValueError(f"Unknown language code: {lang}")

    bin_path = model_path(lang)
    if bin_path.exists():
        return bin_path

    url = FASTTEXT_BASE_URL.format(lang=lang)
    gz_path = bin_path.with_suffix(".bin.gz")

    if progress_cb:
        progress_cb(0.01, f"Downloading fastText model for '{lang}'…")

    def _reporthook(block_num, block_size, total_size):
        if progress_cb and total_size > 0:
            frac = min(block_num * block_size / total_size, 0.9)
            progress_cb(frac, f"Downloading {lang} model… {frac*100:.0f}%")

    urllib.request.urlretrieve(url, gz_path, reporthook=_reporthook)

    if progress_cb:
        progress_cb(0.92, "Decompressing…")

    with gzip.open(gz_path, "rb") as f_in, open(bin_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink(missing_ok=True)

    if progress_cb:
        progress_cb(1.0, "Done.")

    return bin_path


def delete_model(lang: str) -> None:
    p = model_path(lang)
    if p.exists():
        p.unlink()


def encode(
    texts: List[str],
    lang: Optional[str] = None,
    model_file: Optional[str] = None,
    progress_cb: Optional[Callable] = None,
) -> np.ndarray:
    """
    Encode *texts* using a fastText binary model.

    Pass either *lang* (official cc.<lang>.300.bin) or *model_file* (filename
    of a custom .bin placed in FASTTEXT_MODELS_DIR).
    Each document is represented as the mean of its word vectors.
    """
    import fasttext

    if model_file:
        bin_p = FASTTEXT_MODELS_DIR / model_file
        label = model_file
        if not bin_p.exists():
            raise FileNotFoundError(f"FastText model '{model_file}' not found in {FASTTEXT_MODELS_DIR}.")
    elif lang:
        bin_p = model_path(lang)
        label = f"'{lang}'"
        if not bin_p.exists():
            raise FileNotFoundError(
                f"FastText model for '{lang}' not found. Please download it first."
            )
    else:
        raise ValueError("Provide either 'lang' or 'model_file'.")

    if progress_cb:
        progress_cb(0.05, f"Loading fastText model {label}…")

    # Suppress noisy output from fasttext
    import os, sys
    devnull = open(os.devnull, "w")
    old_stderr = sys.stderr
    sys.stderr = devnull
    try:
        ft = fasttext.load_model(str(bin_p))
    finally:
        sys.stderr = old_stderr
        devnull.close()

    n = len(texts)
    embeddings = np.zeros((n, ft.get_dimension()), dtype=np.float32)
    for i, text in enumerate(texts):
        embeddings[i] = ft.get_sentence_vector(text.replace("\n", " "))
        if progress_cb and i % 100 == 0:
            frac = 0.05 + 0.95 * i / n
            keep_going = progress_cb(frac, f"Encoding {i}/{n}…")
            if not keep_going:
                raise RuntimeError("Job cancelled.")

    if progress_cb:
        progress_cb(1.0, "Done.")

    return embeddings
