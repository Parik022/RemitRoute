"""The Vercel function has to start on an image without OpenMP."""
import ctypes
import platform
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(sys.platform != "linux" or platform.machine() != "x86_64", reason="64-bit x86 Linux library")
def test_bundled_openmp_loads():
    lib = ctypes.CDLL(str(Path(__file__).parents[1] / "api" / "lib" / "libgomp.so.1"))
    assert lib.omp_get_max_threads() >= 1
