"""Entry point for the public retrieval-only demo on Streamlit Community Cloud.

Deploy with main file path ``demo/streamlit_app.py``. Streamlit Cloud installs
``demo/requirements.txt`` (CPU-only torch). On first start the index is built from the
fictional sample documents in ``data/sample`` into ``data/demo_index``.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

os.environ.setdefault("DEMO_MODE", "true")
os.environ.setdefault("INDEX_DIR", str(ROOT / "data" / "demo_index"))
sys.path.insert(0, str(ROOT / "src"))

# Chroma needs SQLite >= 3.35; swap in the bundled pysqlite3 if the system one is older.
try:
    import sqlite3

    if tuple(map(int, sqlite3.sqlite_version.split("."))) < (3, 35, 0):
        __import__("pysqlite3")
        sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

# In demo mode the app builds the index from data/sample itself when it is empty.
runpy.run_path(str(ROOT / "app" / "streamlit_app.py"), run_name="__main__")
