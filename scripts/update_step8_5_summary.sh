#!/usr/bin/env bash
# Incremental locked-2022 evaluation + summary refresh for Step 8.5 (idempotent, resumable).
# Run by the systemd timer offgrid-step8-5-summary.timer every 12 h, or by hand:
#   scripts/update_step8_5_summary.sh [gpu]
# Only completed arms (result.json + best.pt) are added; existing per-cycle records are kept and only
# missing groups are computed.  The 2021-based selection rule never reads this output.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
GPU="${1:-${GPU:-2}}"
cd "$ROOT"
echo "$(date -Is) eval start (gpu $GPU)"
CUDA_VISIBLE_DEVICES="$GPU" "$PY" scripts/eval_step8_5_scaling.py --gpu "$GPU" --d-stage || echo "$(date -Is) eval rc=$? (see above)"
echo "$(date -Is) summarize"
"$PY" scripts/summarize_step8_5_scaling.py > "$ROOT/outputs/step8_5_scaling_da12/logs/summarize_last.log" 2>&1 || echo "$(date -Is) summarize rc=$?"
tail -n 3 "$ROOT/outputs/step8_5_scaling_da12/logs/summarize_last.log" | cut -c1-200 || true
echo "$(date -Is) done"
