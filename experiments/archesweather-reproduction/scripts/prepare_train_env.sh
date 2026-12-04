#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$ROOT/geoarches"
# uv from PATH (override with UV=/path/to/uv). Until 2026-12-05 this was the
# absolute path of one user's install, which broke the script on any other
# account. No root is needed: curl -LsSf https://astral.sh/uv/install.sh | sh
UV="${UV:-uv}"
command -v "$UV" >/dev/null 2>&1 || { echo "uv not found on PATH (set UV=... or install it into ~/.local/bin)" >&2; exit 1; }
cd "$REPO"
"$UV" sync --frozen
"$UV" pip install --python "$REPO/.venv/bin/python" --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
"$REPO/.venv/bin/python" -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.device_count())"
"$REPO/.venv/bin/python" -c "import swanlab; from swanlab.integration.pytorch_lightning import SwanLabLogger; print('SwanLab', swanlab.__version__, SwanLabLogger.__name__)"
