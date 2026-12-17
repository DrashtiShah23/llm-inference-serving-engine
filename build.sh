#!/bin/sh
# Build the C++ block manager next to the Python package, for the Python that is first on the PATH.
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
cmake -S . -B build -Dpybind11_DIR="$($PY -m pybind11 --cmakedir)" -DPYTHON_EXECUTABLE="$PY" -DPython_EXECUTABLE="$PY"
cmake --build build
