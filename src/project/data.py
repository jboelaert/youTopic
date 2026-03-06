"""
Data loading and validation utilities for youTopic projects.

Supports CSV and Parquet input formats.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd


# ── Loading ────────────────────────────────────────────────────────────────────

def load_file(path_or_buffer, filename: str = "") -> pd.DataFrame:
    """
    Load a CSV or Parquet file into a DataFrame.
    *path_or_buffer* can be a file path (str/Path) or a Streamlit UploadedFile.
    """
    name = filename or (str(path_or_buffer) if isinstance(path_or_buffer, (str, Path)) else "")
    ext = Path(name).suffix.lower()
    if ext == ".parquet":
        return pd.read_parquet(path_or_buffer)
    elif ext in (".csv", ".tsv", ".txt"):
        sep = "\t" if ext in (".tsv", ".txt") else ","
        return pd.read_csv(path_or_buffer, sep=sep, low_memory=False)
    else:
        # Try parquet first, then CSV
        try:
            return pd.read_parquet(path_or_buffer)
        except Exception:
            return pd.read_csv(path_or_buffer, low_memory=False)


def load_project_data(project_dir: Path) -> pd.DataFrame:
    """Load the canonical data.parquet for a project."""
    return pd.read_parquet(project_dir / "data.parquet")


# ── Text concatenation ─────────────────────────────────────────────────────────

def concat_text_columns(df: pd.DataFrame, text_cols: List[str], sep: str = "\n") -> pd.Series:
    """
    Concatenate multiple text columns into a single Series of strings.
    NaN values are replaced with empty strings before joining.
    """
    cols = [df[c].fillna("").astype(str) for c in text_cols]
    if len(cols) == 1:
        return cols[0]
    combined = cols[0]
    for c in cols[1:]:
        combined = combined + sep + c
    return combined.str.strip()


# ── ID validation ──────────────────────────────────────────────────────────────

def validate_id_column(df: pd.DataFrame, id_col: str) -> Tuple[bool, str]:
    """
    Validate that *id_col* can serve as a unique document identifier.
    Returns (is_valid, message).
    """
    if id_col not in df.columns:
        return False, f"Column '{id_col}' not found in dataset."
    series = df[id_col]
    if series.isna().any():
        n = series.isna().sum()
        return False, f"Column '{id_col}' contains {n} null value(s)."
    if series.duplicated().any():
        n = series.duplicated().sum()
        return False, f"Column '{id_col}' contains {n} duplicate value(s)."
    return True, "OK"


def get_text_columns(df: pd.DataFrame) -> List[str]:
    """Return columns that are likely to contain text (object / string dtype)."""
    return [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]


def prepare_corpus(
    df: pd.DataFrame,
    text_cols: List[str],
    id_col: Optional[str] = None,
) -> Tuple[List[str], List[str]]:
    """
    Build the corpus (list of doc strings) and doc_ids.

    If *id_col* is None, integer indices are used as doc_ids.
    Returns (texts, doc_ids).
    """
    texts = concat_text_columns(df, text_cols).tolist()
    if id_col and id_col in df.columns:
        doc_ids = df[id_col].astype(str).tolist()
    else:
        doc_ids = [str(i) for i in range(len(df))]
    return texts, doc_ids
