"""Vercel entry point: the FastAPI service as one function. The page in web/ is served as static files."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
os.environ.setdefault("REMITROUTE_DB", "/tmp/remitroute.db")  # the only writable folder there

from remitroute.service import app  # noqa: E402,F401
