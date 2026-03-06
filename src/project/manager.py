"""
ProjectManager: CRUD operations on youTopic projects.

Projects are stored in <app_dir>/data/projects/<uuid>/
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from src.config import PROJECTS_DIR
from src.project.data import load_file, validate_id_column


class ProjectManager:
    """Manages project lifecycle on disk."""

    # ── Listing ────────────────────────────────────────────────────────────────

    @staticmethod
    def list_projects() -> List[Dict]:
        """Return a list of project metadata dicts, sorted by created_at desc."""
        projects = []
        for p in PROJECTS_DIR.iterdir():
            meta_path = p / "metadata.json"
            if p.is_dir() and meta_path.exists():
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    meta["project_id"] = p.name
                    projects.append(meta)
                except Exception:
                    pass
        projects.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return projects

    @staticmethod
    def get_project(project_id: str) -> Optional[Dict]:
        """Return metadata dict for a project, or None if not found."""
        meta_path = PROJECTS_DIR / project_id / "metadata.json"
        if not meta_path.exists():
            return None
        with open(meta_path) as f:
            meta = json.load(f)
        meta["project_id"] = project_id
        return meta

    # ── Creation ───────────────────────────────────────────────────────────────

    @staticmethod
    def create_project(
        name: str,
        uploaded_file,
        text_cols: List[str],
        id_col: Optional[str],
        filename: str = "",
    ) -> str:
        """
        Create a new project from an uploaded file.

        Returns the new project_id (UUID string).
        Raises ValueError on validation errors.
        """
        # Load dataframe
        df = load_file(uploaded_file, filename or getattr(uploaded_file, "name", ""))

        # Validate text columns
        missing = [c for c in text_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Text columns not found: {missing}")

        # Validate ID column
        if id_col:
            ok, msg = validate_id_column(df, id_col)
            if not ok:
                raise ValueError(msg)

        # Build project directory
        project_id = str(uuid.uuid4())
        project_dir = PROJECTS_DIR / project_id
        project_dir.mkdir(parents=True)
        (project_dir / "embeddings").mkdir()
        (project_dir / "visualizations").mkdir()
        (project_dir / "topics").mkdir()

        # Save data
        df.to_parquet(project_dir / "data.parquet", index=False)

        # Save metadata
        metadata = {
            "name": name,
            "text_cols": text_cols,
            "id_col": id_col,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "n_docs": len(df),
            "columns": list(df.columns),
        }
        with open(project_dir / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Initialize index files
        for subdir in ["embeddings", "visualizations", "topics"]:
            with open(project_dir / subdir / "index.json", "w") as f:
                json.dump([], f)

        return project_id

    # ── Renaming ───────────────────────────────────────────────────────────────

    @staticmethod
    def rename_project(project_id: str, new_name: str) -> None:
        """Rename a project (updates metadata.json only)."""
        meta_path = PROJECTS_DIR / project_id / "metadata.json"
        with open(meta_path) as f:
            meta = json.load(f)
        meta["name"] = new_name
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    # ── Deletion ───────────────────────────────────────────────────────────────

    @staticmethod
    def delete_project(project_id: str) -> None:
        """Delete a project and all its data from disk."""
        project_dir = PROJECTS_DIR / project_id
        if project_dir.exists():
            shutil.rmtree(project_dir)

    # ── Data access ────────────────────────────────────────────────────────────

    @staticmethod
    def load_data(project_id: str) -> pd.DataFrame:
        """Load the project's data.parquet."""
        return pd.read_parquet(PROJECTS_DIR / project_id / "data.parquet")

    @staticmethod
    def project_dir(project_id: str) -> Path:
        return PROJECTS_DIR / project_id
