#!/usr/bin/env bash
# Migration keep-set tool: carries the non-regenerable, gitignored assets onto a
# fresh `git clone`, and removes the regenerable bulk from this machine.
#
#   scripts/migration_keep_set.sh --plan              sizes + consistency checks (writes nothing)
#   scripts/migration_keep_set.sh --apply DEST_ROOT    copy keep set into a clone, then verify
#   scripts/migration_keep_set.sh --verify DEST_ROOT   verify an existing copy (sha256 of every file)
#   scripts/migration_keep_set.sh --purge --yes        delete regenerable data on THIS machine
#   scripts/migration_keep_set.sh --list keep|purge    print a set (used by the evidence checker)
#
# Keep set  = outputs/ minus scripts/migration_keep.rules  +  evidence *.log under experiments/
# Purge set = that excluded bulk  +  the fixed regenerable entries listed below.
# Before any copy or delete the tool asserts that no keep file lies inside a
# purged entry, so what is purged is exactly what is not copied. Re-preparation
# recipes for everything purged are in docs/MIGRATION_GUIDE.md.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RULES=$ROOT/scripts/migration_keep.rules
MODE=${1:-}
ARG=${2:-}

# Regenerable bulk outside outputs/ (never copied; deleted by --purge).
PURGE_FIXED=(
  experiments/aifs-background/data
  experiments/aifs-background/.venv
  experiments/aifs-background/v1.1/.venv
  experiments/aifs-background/v1.1/aifs-single-mse-1.1.ckpt
  experiments/archesweather-reproduction/data
  experiments/archesweather-reproduction/data-venv
  experiments/archesweather-reproduction/geoarches
)
# Regenerable directories inside outputs/. Removed as a WHOLE directory, so each
# needs a "- /dir/" rule in $RULES (asserted): the generators that own them
# resume from a manifest that assumes its files exist, and nothing may be left
# behind inside. Symlinked aliases of these families are wiring and are kept.
PURGE_OUTPUTS=(
  single_da_12_aifs_background/backgrounds
  single_da_05_input82_ablation/backgrounds
  fullstate_backgrounds_test_2022
  bg_t2m_train_2018_2020
  bg_t2m_val_2021
  bg_t2m_test_2022
  metar_multivar_cache
  cache
  da_sample_cache
  da_test_sample_cache
)

# Non-regenerable assets that must travel with the keep set. Every entry is
# asserted to be in the keep list before any copy or delete, as are all trained
# weights under outputs/.
REQUIRED_KEPT=(
  outputs/forecast_freeze/archesweather_250k_20261031/checkpoint.ckpt
  outputs/forecast_freeze/archesweather_250k_20261031/manifest.json
  outputs/normalization/norm_stats_train_2018_2020.json
  outputs/single_da_12_aifs_background/normalization.json
  outputs/single_da_12_aifs_background/seed42/da/formal/best.pt
  outputs/single_da_12_aifs_background/seed42/da/formal/result.json
  outputs/single_da_12_aifs_background/seed43/da/formal/best.pt
  outputs/single_da_12_aifs_background/seed42/neural_correction/formal/best.pt
  outputs/single_da_12_aifs_background/seed43/neural_correction/formal/best.pt
  outputs/single_da_09_full82_loss_balanced/seed42/da/formal/best.pt
  outputs/single_da_09_full82_loss_balanced/seed43/da/formal/best.pt
  outputs/single_da_11_multiscale/seed42/da/formal/best.pt
  outputs/single_da_11_multiscale/seed43/da/formal/best.pt
  outputs/single_da_08_full82_large/seed42/da/formal/best.pt
  outputs/single_da_08_full82_large/seed43/da/formal/best.pt
)

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

die() { echo "ERROR: $*" >&2; exit 1; }
gb() { awk -v b="${1:-0}" 'BEGIN{printf "%.2f", b/1e9}'; }

sanity_root() {
  [ -d "$ROOT/.git" ] && [ -d "$ROOT/outputs" ] && [ -d "$ROOT/experiments" ] \
    || die "$ROOT does not look like the offgrid-da repository root"
}

# Evidence logs live next to the code that produced them and are gitignored
# (*.log); the experiment-log index cites them, so they belong to the keep set.
evidence_logs() {  # LF-separated, relative to ROOT
  (cd "$ROOT" && find experiments -type f -name '*.log' \
      -not -path '*/data/*' -not -path '*/.venv/*' -not -path '*/geoarches/*' \
      -not -path '*/data-venv/*' | sort) || true
}

build_lists() {  # -> $TMP/keep.txt (LF, files+symlinks), $TMP/keep0, $TMP/purge.txt (entries)
  local dummy="$TMP/empty" p
  mkdir -p "$dummy"
  {
    rsync -a -n --out-format='%n' --filter="merge $RULES" "$ROOT/outputs/" "$dummy/" \
      | grep -v '/$' | sed 's#^#outputs/#' || true
    evidence_logs
  } | sort > "$TMP/keep.txt"
  {
    for p in "${PURGE_FIXED[@]}"; do
      if [ -e "$ROOT/$p" ] || [ -L "$ROOT/$p" ]; then printf '%s\n' "$p"; fi
    done
    # A family that is itself a symlink was relocated to another disk (guide §3, 2026-12-11):
    # it is still regenerable data, so it stays in this list for the plan and the evidence
    # checker. purge() keeps its own "not a symlink" guard and never follows such a link.
    for p in "${PURGE_OUTPUTS[@]}"; do
      if [ -d "$ROOT/outputs/$p" ]; then printf 'outputs/%s\n' "$p"; fi
    done
    (cd "$ROOT" && find outputs -type f \( -name '*.lock' -o -name '*.pid' \) | sort) || true
  } > "$TMP/purge.txt"
  return 0
}

# sizes need NUL-separated lists (no filename assumptions); entries are whole
# directories, so hardlinked background files are counted once.
size_of() {  # size_of <LF list of paths relative to ROOT> [extra du options, e.g. -L to follow relocated families]
  [ -s "$1" ] || { echo 0; return; }
  tr '\n' '\0' < "$1" | (cd "$ROOT" && du -cb --apparent-size ${2:-} --files0-from=- 2>/dev/null | tail -1 | cut -f1)
}

check_rules_mirror() {
  local p
  for p in "${PURGE_OUTPUTS[@]}"; do
    grep -qxF -- "- /$p/" "$RULES" || die "outputs/$p is purged but has no '- /$p/' rule in $RULES"
    if grep -qE "^\+ /$p(/|$)" "$RULES"; then
      die "$RULES keeps files inside the purged directory outputs/$p (a manifest without its files breaks the generator)"
    fi
  done
  return 0
}

check_disjoint() {  # after build_lists: no keep file may lie inside a purged entry
  local p n=0 c
  while IFS= read -r p; do
    if [ -d "$ROOT/$p" ]; then
      c=$(awk -v pre="$p/" 'index($0, pre) == 1 {n++} END {print n + 0}' "$TMP/keep.txt")
      if [ "$c" -ne 0 ]; then echo "  $c keep files inside purged $p (first: $(awk -v pre="$p/" 'index($0, pre) == 1 {print; exit}' "$TMP/keep.txt"))" >&2; n=$((n + c)); fi
    elif grep -qxF -- "$p" "$TMP/keep.txt"; then
      echo "  $p is in both sets" >&2; n=$((n + 1))
    fi
  done < "$TMP/purge.txt"
  [ "$n" -eq 0 ] || die "keep and purge sets overlap ($n file(s))"
  return 0
}

check_required_kept() {  # after build_lists
  local f n=0
  for f in "${REQUIRED_KEPT[@]}"; do
    [ -f "$ROOT/$f" ] || die "required file missing on disk: $f"
    grep -qxF -- "$f" "$TMP/keep.txt" || die "$f is not in the keep set (check $RULES)"
  done
  # No trained weight anywhere under outputs/ may fall outside the keep set.
  while IFS= read -r -d '' f; do
    grep -qxF -- "$f" "$TMP/keep.txt" || die "trained weight not in the keep set: $f"
    n=$((n + 1))
  done < <(cd "$ROOT" && find outputs/ -type f \( -name best.pt -o -name '*.ckpt' \) -print0)   # trailing slash: outputs itself may be a symlink (guide §3)
  echo "required assets: ${#REQUIRED_KEPT[@]} named files + $n trained weights, all in the keep set" >&2
  return 0
}

check_all() {  # sanity_root + rules + lists + every consistency assertion
  sanity_root
  check_rules_mirror
  build_lists
  check_disjoint
  check_required_kept
}

plan() {
  check_all
  printf 'keep set : %6d entries  %8s GB  (copied onto a fresh clone on the new machine)\n' \
    "$(wc -l < "$TMP/keep.txt")" "$(gb "$(size_of "$TMP/keep.txt")")"
  printf 'purge set: %6d entries  %8s GB  (deleted here; regenerable per MIGRATION_GUIDE.md)\n' \
    "$(wc -l < "$TMP/purge.txt")" "$(gb "$(size_of "$TMP/purge.txt" -L)")"
  echo "keep/purge overlap: 0"
  echo "purge set:"
  { grep -vE '\.(lock|pid)$' "$TMP/purge.txt" || true; } | sed 's/^/  /'
  echo "  + $(grep -cE '\.(lock|pid)$' "$TMP/purge.txt" || true) stale runtime *.lock / *.pid files under outputs/"
  echo "kept symlinks under outputs/ (aliases of purged families; copied, not followed): $(cd "$ROOT" && find outputs/ -type l | sort | grep -Fxf "$TMP/keep.txt" | tr '\n' ' ')"
  echo "relocated families (symlink to another disk; in the purge list, link not copied): $(for p in "${PURGE_OUTPUTS[@]}"; do [ -L "$ROOT/outputs/$p" ] && printf 'outputs/%s ' "$p"; done)"
  return 0
}

dest_root() {
  [ -n "$ARG" ] || die "usage: $0 $MODE DEST_ROOT"
  local dest
  dest=$(cd "$ARG" 2>/dev/null && pwd) || die "cannot cd to '$ARG'"
  [ -d "$dest/.git" ] || die "$dest is not a git clone"
  if [ "$dest" = "$ROOT" ] || [[ "$dest" == "$ROOT"/* ]] || [[ "$ROOT" == "$dest"/* ]]; then
    die "destination must be a separate tree"
  fi
  echo "$dest"
}

apply_keep_set() {
  local dest; dest=$(dest_root)
  check_all
  echo "copying outputs/ keep set -> $dest/outputs/"
  rsync -aH --filter="merge $RULES" "$ROOT/outputs/" "$dest/outputs/"
  local logs="$TMP/logs0"
  evidence_logs > "$TMP/logs.txt"; tr '\n' '\0' < "$TMP/logs.txt" > "$logs"
  echo "copying $(wc -l < "$TMP/logs.txt") evidence logs -> $dest/experiments/**"
  (cd "$ROOT" && rsync -a --from0 --files-from="$logs" ./ "$dest/")
  verify_keep_set "$dest"
}

verify_keep_set() {  # $1 = destination root
  local dest; dest=$(cd "$1" && pwd)
  check_all
  tr '\n' '\0' < "$TMP/keep.txt" > "$TMP/keep0"
  # sha256sum follows symlinks and fails on symlinked directories (which would
  # abort this script under pipefail), so its status is ignored here and symlinks
  # are compared by target instead. A regular file missing in the destination
  # simply yields no line, which the diff below reports.
  (cd "$ROOT" && { xargs -0 sha256sum < "$TMP/keep0" 2>/dev/null || true; }) | sort -k2 > "$TMP/src.sha"
  (cd "$dest" && { xargs -0 sha256sum < "$TMP/keep0" 2>/dev/null || true; }) | sort -k2 > "$TMP/dst.sha"
  (cd "$ROOT" && find outputs -type l -printf '%p -> %l\n' | sort) > "$TMP/src.ln"
  (cd "$dest" && find outputs -type l -printf '%p -> %l\n' | sort) > "$TMP/dst.ln"
  if diff -q "$TMP/src.sha" "$TMP/dst.sha" >/dev/null && diff -q "$TMP/src.ln" "$TMP/dst.ln" >/dev/null; then
    echo "VERIFIED: $(wc -l < "$TMP/src.sha") files with identical sha256 and $(wc -l < "$TMP/src.ln") symlinks, in $dest"
  else
    echo "MISMATCH between $ROOT and $dest ('<' only = absent or different in the destination):" >&2
    diff "$TMP/src.sha" "$TMP/dst.sha" | head -20 >&2
    diff "$TMP/src.ln" "$TMP/dst.ln" | head -20 >&2
    exit 1
  fi
  return 0
}

purge() {
  [ "${ARG:-}" = "--yes" ] || die "--purge deletes regenerable data on this machine; rerun as '--purge --yes'"
  plan
  local p
  echo "deleting..."
  for p in "${PURGE_FIXED[@]}"; do
    if [ -e "$ROOT/$p" ] || [ -L "$ROOT/$p" ]; then rm -rf --one-file-system -- "$ROOT/$p"; fi
  done
  for p in "${PURGE_OUTPUTS[@]}"; do
    if [ -d "$ROOT/outputs/$p" ] && [ ! -L "$ROOT/outputs/$p" ]; then rm -rf --one-file-system -- "$ROOT/outputs/$p"; fi
  done
  find "$ROOT/outputs" -type f \( -name '*.lock' -o -name '*.pid' \) -delete
  echo "after purge:"
  echo "  repository directory: $(du -sh "$ROOT" | cut -f1)"
  echo "  tracked files changed by the purge: $(cd "$ROOT" && git status -s | wc -l) (must be 0)"
  return 0
}

list_mode() {  # --list keep|purge : print a set (one path per line, relative to ROOT)
  check_all
  case "${ARG:-}" in
    keep) cat "$TMP/keep.txt" ;;
    purge) cat "$TMP/purge.txt" ;;
    *) die "usage: $0 --list keep|purge" ;;
  esac
  return 0
}

case "$MODE" in
  --plan) plan ;;
  --apply) apply_keep_set ;;
  --verify) dest_root >/dev/null; verify_keep_set "$ARG" ;;
  --purge) purge ;;
  --list) list_mode ;;
  *) sed -n '5,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
