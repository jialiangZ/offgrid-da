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
# The (patched) lock resolves torch 2.13.0 from PyPI, i.e. the CUDA 13 build that needs driver >= 580.
# Until 2026-12-05 the next line forced torch 2.5.1+cu124 after the sync, to match the torch of the
# ArchesWeather-250k training environment (RTX 4090, bit-exact inference). Blackwell GPUs (sm_120) have
# no cu124 kernels, so the downgrade is opt-in now, for Ada GPUs only:
#   GEOARCHES_TORCH124=1 ../../scripts/prepare_train_env.sh
if [[ "${GEOARCHES_TORCH124:-0}" == "1" ]]; then
    "$UV" pip install --python "$REPO/.venv/bin/python" --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1 torchvision==0.20.1
fi
"$REPO/.venv/bin/python" - <<'EOF'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False"
cap = torch.cuda.get_device_capability(0)
arch = torch.cuda.get_arch_list()
assert f"sm_{cap[0]}{cap[1]}" in arch, f"this torch build carries no kernels for sm_{cap[0]}{cap[1]}: {arch}"
print(torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count(), f"sm_{cap[0]}{cap[1]}", arch)
EOF
"$REPO/.venv/bin/python" -c "import swanlab; from swanlab.integration.pytorch_lightning import SwanLabLogger; print('SwanLab', swanlab.__version__, SwanLabLogger.__name__)"
