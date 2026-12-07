"""Evaluation scripts use their own local index, so they never touch the app's database."""

import os
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"
os.environ.setdefault("DATABASE_URL", f"sqlite+aiosqlite:///{DATA}/evaluation/index.db")
os.environ.setdefault("QDRANT_PATH", str(DATA / "evaluation" / "qdrant"))
