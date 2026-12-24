`libgomp.so.1` is GCC's OpenMP runtime for 64-bit x86 Linux. LightGBM needs it and Vercel's Python image
does not have it, so `api/index.py` loads this copy when the system has none.

It is the unmodified build (debug symbols stripped) from conda-forge, `libgomp-15.3.0-he0feb66_10`, licensed
GPL-3.0-only with the GCC Runtime Library Exception (`RUNTIME.LIBRARY.EXCEPTION`). Source:
https://gcc.gnu.org/git/?p=gcc.git and https://github.com/conda-forge/ctng-compilers-feedstock.
