#!/usr/bin/env bash
# Snapshot the exact package sets of the project environments into
# docs/env_freeze/<name>.txt, as the reference for rebuilding them on another
# machine (diff against a fresh `uv pip freeze` there). Purely read-only.
#
# Why: experiments/aifs-background/v1.1 has no pyproject/lockfile (its versions
# were hand-pinned, see docs/MIGRATION_GUIDE.md §4.7), the root project has no
# lockfile, and the dependency lockfiles that do exist were ignored by the
# `*.lock` rule until 2026-12-03.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# OUT=<dir> freezes elsewhere, e.g. for a second machine (docs/env_freeze/<machine>/); the
# top-level files are the 2026-12-03 (RTX 4090) reference and are kept as evidence.
OUT=${OUT:-$ROOT/docs/env_freeze}
mkdir -p "$OUT"

freeze() {  # freeze <name> <venv-dir relative to ROOT>
  local name=$1 venv=$2 py
  py=$ROOT/$venv/bin/python
  if [ ! -x "$py" ]; then echo "skip $name: $venv missing" >&2; return 0; fi
  {
    echo "# $name  ($venv)  frozen $(date -Is) on $(hostname)"
    echo "# python: $($py -V 2>&1) | uv: $(uv --version 2>/dev/null | cut -d' ' -f2)"
    echo "# host: $(uname -srm)"
    echo "# GPU/driver: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sort -u | tr '\n' ';')"
    echo "# torch build: $($py -c 'import torch; print(torch.__version__, "cuda", torch.version.cuda)' 2>/dev/null || echo n/a)"
    uv pip freeze --python "$py"
  } > "$OUT/$name.txt"
  echo "$name: $(grep -vc '^#' "$OUT/$name.txt") packages -> docs/env_freeze/$name.txt"
}

freeze root .venv
freeze aifs_v1.1 experiments/aifs-background/v1.1/.venv
freeze geoarches experiments/archesweather-reproduction/geoarches/.venv
