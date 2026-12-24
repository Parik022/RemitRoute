"""Vercel entry point: the FastAPI service as one function. The page in web/ is served as static files."""
import ctypes
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

try:
    ctypes.CDLL("libgomp.so.1")
except OSError:  # Vercel's image has no OpenMP runtime; once loaded here, LightGBM finds it by name
    ctypes.CDLL(str(HERE / "lib" / "libgomp.so.1"), mode=ctypes.RTLD_GLOBAL)

sys.path.insert(0, str(HERE.parent / "src"))
os.environ.setdefault("REMITROUTE_DB", "/tmp/remitroute.db")  # the only writable folder there

from remitroute.service import app  # noqa: E402,F401
