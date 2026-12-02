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
# Purge set = that excluded bulk  +  the fixed regenerable dirs listed below.
# The two are asserted disjoint before any copy or delete, so what is purged is
# exactly what is not copied. Re-preparation recipes for everything purged are
# in docs/MIGRATION_GUIDE.md.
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
# Regenerable bulk inside outputs/. Must mirror the directory "-" rules in
# $RULES (asserted below). Their top-level manifest.json / m2_diagnostic.json
# provenance records are kept and survive the purge.
PURGE_OUTPUTS=(
  single_da_12_aifs_background/backgrounds
  single_da_05_input82_ablation/backgrounds
  metar_multivar_cache
  fullstate_backgrounds_test_2022
  cache
  da_sample_cache
  da_test_sample_cache
  bg_t2m_train_2018_2020
  bg_t2m_val_2021
  bg_t2m_test_2022
  arches_backgrounds_train_2018_2020
  arches_backgrounds_val_2021
)
# Members of PURGE_OUTPUTS removed as a whole (content-addressed caches: nothing
# but hash-named entries). Listed as one directory entry so that citations of the
# directory itself classify as regenerable. Their rules must be the "- /dir/" form.
WHOLE_DIR_PURGE=(
  metar_multivar_cache
  cache
  da_sample_cache
  da_test_sample_cache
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

build_lists() {  # -> $TMP/keep.txt (LF), $TMP/keep0, $TMP/purge0 (NUL)
  local dummy="$TMP/empty" p d
  mkdir -p "$dummy"
  {
    rsync -a -n --out-format='%n' --filter="merge $RULES" "$ROOT/outputs/" "$dummy/" \
      | grep -v '/$' | sed 's#^#outputs/#' || true
    evidence_logs
  } | sort > "$TMP/keep.txt"
  tr '\n' '\0' < "$TMP/keep.txt" > "$TMP/keep0"
  {
    for p in "${PURGE_FIXED[@]}"; do [ -e "$ROOT/$p" ] && printf '%s\0' "$p"; done
    for d in "${PURGE_OUTPUTS[@]}"; do
      [ -d "$ROOT/outputs/$d" ] && [ ! -L "$ROOT/outputs/$d" ] || continue
      if whole_dir_purged "$d"; then printf 'outputs/%s\0' "$d"; continue; fi
      (cd "$ROOT" && find "outputs/$d" -mindepth 1 \
          ! -name manifest.json ! -name m2_diagnostic.json -print0)
    done
    (cd "$ROOT" && find outputs -type f \( -name '*.lock' -o -name '*.pid' \) -print0)
  } > "$TMP/purge0" || true
  return 0
}

size_of() {  # size_of <NUL list> -> bytes; hardlinked files are counted once
  [ -s "$1" ] || { echo 0; return; }
  du -cb --apparent-size --files0-from="$1" 2>/dev/null | tail -1 | cut -f1
}

in_array() { local x; for x in "${@:2}"; do [ "$x" = "$1" ] && return 0; done; return 1; }
whole_dir_purged() { in_array "$1" "${WHOLE_DIR_PURGE[@]}"; }

check_rules_mirror() {
  local d
  # Every purged outputs/ entry has a matching '-' rule, so "purged" == "not copied".
  for d in "${PURGE_OUTPUTS[@]}"; do
    grep -qE "^- /$d(/\*|/)$" "$RULES" || die "outputs/$d is purged but has no matching '-' rule in $RULES"
  done
  for d in "${WHOLE_DIR_PURGE[@]}"; do
    in_array "$d" "${PURGE_OUTPUTS[@]}" || die "WHOLE_DIR_PURGE '$d' is not in PURGE_OUTPUTS"
    grep -qxF -- "- /$d/" "$RULES" || die "whole-dir purge '$d' needs a '- /$d/' rule in $RULES"
  done
  # Dirs purged with the "/*" form keep their provenance records: the purge
  # selector (find ! -name manifest.json ! -name m2_diagnostic.json) and the
  # rules ("+ /*/manifest.json", "+ /*/m2_diagnostic.json") must agree.
  grep -qxE '\+ /\*/manifest\.json' "$RULES" || die "$RULES lost its '+ /*/manifest.json' rule"
  grep -qxE '\+ /\*/m2_diagnostic\.json' "$RULES" || die "$RULES lost its '+ /*/m2_diagnostic.json' rule"
  return 0
}

# Non-regenerable assets that must travel with the keep set. Every entry is
# asserted to be in the keep list before any copy or delete. (A rule edit on
# 2026-12-03 silently dropped the second-level manifests - "+ /*/manifest.json"
# is one level deep - and only a dry run caught it.)
REQUIRED_KEPT=(
  outputs/forecast_freeze/archesweather_250k_20261031/checkpoint.ckpt
  outputs/forecast_freeze/archesweather_250k_20261031/manifest.json
  outputs/normalization/norm_stats_train_2018_2020.json
  outputs/single_da_12_aifs_background/normalization.json
  outputs/single_da_12_aifs_background/backgrounds/manifest.json
  outputs/single_da_05_input82_ablation/backgrounds/manifest.json
  outputs/bg_t2m_train_2018_2020/manifest.json
  outputs/bg_t2m_train_2018_2020/m2_diagnostic.json
  outputs/bg_t2m_val_2021/manifest.json
  outputs/bg_t2m_test_2022/manifest.json
  outputs/fullstate_backgrounds_test_2022/manifest.json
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
  done < <(cd "$ROOT" && find outputs -type f \( -name best.pt -o -name '*.ckpt' \) -print0)
  echo "required assets: ${#REQUIRED_KEPT[@]} named files + $n trained weights, all in the keep set"
  return 0
}

plan() {
  sanity_root
  check_rules_mirror
  build_lists
  check_required_kept
  tr '\0' '\n' < "$TMP/purge0" | sort > "$TMP/purge.txt"
  comm -12 "$TMP/keep.txt" "$TMP/purge.txt" > "$TMP/overlap.txt"
  local n_keep n_purge n_overlap
  n_keep=$(wc -l < "$TMP/keep.txt"); n_purge=$(wc -l < "$TMP/purge.txt")
  n_overlap=$(wc -l < "$TMP/overlap.txt")
  printf 'keep set : %6d files  %8s GB  (copied onto a fresh clone on the new machine)\n' \
    "$n_keep" "$(gb "$(size_of "$TMP/keep0")")"
  printf 'purge set: %6d files  %8s GB  (deleted here; regenerable per MIGRATION_GUIDE.md)\n' \
    "$n_purge" "$(gb "$(size_of "$TMP/purge0")")"
  printf 'overlap  : %6d files  (must be 0)\n' "$n_overlap"
  if [ "$n_overlap" -ne 0 ]; then head -20 "$TMP/overlap.txt"; die "keep and purge sets overlap"; fi
  echo "purge set, by entry:"
  local p
  for p in "${PURGE_FIXED[@]}"; do [ -e "$ROOT/$p" ] && echo "  $p"; done
  for p in "${PURGE_OUTPUTS[@]}"; do
    if [ -d "$ROOT/outputs/$p" ] && [ ! -L "$ROOT/outputs/$p" ]; then echo "  outputs/$p"; fi
  done
  echo "  outputs/**/*.lock and outputs/**/*.pid (stale runtime locks)"
  echo "kept symlinks under outputs/ (aliases of purged families; copied, not followed): $(cd "$ROOT" && find outputs -type l | wc -l)"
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
  plan
  echo "copying outputs/ keep set -> $dest/outputs/"
  rsync -aH --filter="merge $RULES" "$ROOT/outputs/" "$dest/outputs/"
  evidence_logs > "$TMP/logs.txt"; tr '\n' '\0' < "$TMP/logs.txt" > "$TMP/logs0"
  echo "copying $(wc -l < "$TMP/logs.txt") evidence logs -> $dest/experiments/**"
  (cd "$ROOT" && rsync -a --from0 --files-from="$TMP/logs0" ./ "$dest/")
  verify_keep_set "$dest"
}

verify_keep_set() {  # $1 = destination root
  local dest; dest=$(cd "$1" && pwd)
  sanity_root; check_rules_mirror; build_lists; check_required_kept
  (cd "$ROOT" && xargs -0 sha256sum < "$TMP/keep0" 2>/dev/null) | sort -k2 > "$TMP/src.sha"
  (cd "$dest" && xargs -0 sha256sum < "$TMP/keep0" 2>/dev/null) | sort -k2 > "$TMP/dst.sha" || true
  # sha256sum follows symlinks (and says nothing usable about symlinked dirs), so
  # symlinks are compared by target instead.
  (cd "$ROOT" && find outputs -type l -printf '%p -> %l\n' | sort) > "$TMP/src.ln"
  (cd "$dest" && find outputs -type l -printf '%p -> %l\n' | sort) > "$TMP/dst.ln" || true
  if diff -q "$TMP/src.sha" "$TMP/dst.sha" >/dev/null && diff -q "$TMP/src.ln" "$TMP/dst.ln" >/dev/null; then
    echo "VERIFIED: $(wc -l < "$TMP/src.sha") files with identical sha256 and $(wc -l < "$TMP/src.ln") symlinks, in $dest"
  else
    echo "MISMATCH between $ROOT and $dest (first lines; a file absent in the destination shows as '<' only):" >&2
    diff "$TMP/src.sha" "$TMP/dst.sha" | head -20 >&2
    diff "$TMP/src.ln" "$TMP/dst.ln" | head -20 >&2
    exit 1
  fi
  return 0
}

purge() {
  [ "${ARG:-}" = "--yes" ] || die "--purge deletes regenerable data on this machine; rerun as '--purge --yes'"
  plan
  local p d
  echo "deleting..."
  for p in "${PURGE_FIXED[@]}"; do
    if [ -e "$ROOT/$p" ] || [ -L "$ROOT/$p" ]; then rm -rf --one-file-system -- "$ROOT/$p"; fi
  done
  for d in "${PURGE_OUTPUTS[@]}"; do
    # Symlinked aliases (arches_backgrounds_* -> bg_t2m_*) are wiring, not bulk:
    # they are copied, never followed into and never removed here.
    [ -d "$ROOT/outputs/$d" ] && [ ! -L "$ROOT/outputs/$d" ] || continue
    # Same selector as build_lists: provenance records survive, the bulk does not.
    find "$ROOT/outputs/$d" -mindepth 1 ! -name manifest.json ! -name m2_diagnostic.json -delete
    rmdir "$ROOT/outputs/$d" 2>/dev/null || true
  done
  find "$ROOT/outputs" -type f \( -name '*.lock' -o -name '*.pid' \) -delete
  echo "after purge:"
  echo "  repository directory: $(du -sh "$ROOT" | cut -f1)"
  echo "  tracked files changed by the purge: $(cd "$ROOT" && git status -s | wc -l) (must be 0)"
  return 0
}

list_mode() {  # --list keep|purge : print a set (one path per line, relative to ROOT)
  sanity_root; check_rules_mirror; build_lists
  case "${ARG:-}" in
    keep) cat "$TMP/keep.txt" ;;
    purge) tr '\0' '\n' < "$TMP/purge0" | sort ;;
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
