#!/usr/bin/env bash
# Create the isolated BUFR-decoding environment used by scripts/nnja_bufr_decode.py (NNJA adpupa BUFR -> parquet).
# The project venv (.venv) is deliberately NOT modified: pybufrkit is a pure-Python BUFR decoder and only the
# audit/decoder step needs it.  eccodes from PyPI (eccodeslib) is a GRIB-only build and cannot decode BUFR here.
set -euo pipefail
VENV="${1:-/home/user/ssd/jialiang/offgrid-da/venv-bufr}"
uv venv "$VENV" -q
uv pip install --python "$VENV/bin/python" -q pybufrkit pandas pyarrow
"$VENV/bin/python" -c "import pybufrkit, pandas, pyarrow; print('bufr venv ok', pybufrkit.__version__, pandas.__version__, pyarrow.__version__)"
