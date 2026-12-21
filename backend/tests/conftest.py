"""Pytest configuration: force offline, local-fallback modes before importing the app."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["GEMINI_API_KEY"] = ""
os.environ["MONGODB_URI"] = ""
os.environ["QDRANT_URL"] = ""
os.environ.setdefault("SELF_BASE_URL", "http://127.0.0.1:8000")
