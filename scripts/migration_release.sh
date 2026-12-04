#!/usr/bin/env bash
# Pack the migration keep set for a GitHub Release, then fetch and unpack it on the
# new machine. No root and no gh are needed there.
#
#   scripts/migration_release.sh pack OUT_DIR [MAX_PART_BYTES]   old machine: write the release files
#   scripts/migration_release.sh fetch PARTS_DIR                new machine: download them from the Release
#   scripts/migration_release.sh unpack PARTS_DIR                new machine: inside a fresh clone
#
# The keep set is what scripts/migration_keep_set.sh --list keep prints (that runs
# the same consistency assertions as --plan). pack writes into OUT_DIR:
#   offgrid-da-keep-set-<sha12>.partNN.tar.gz   independent archives of keep-set paths
#   MANIFEST.sha256                             digest of every keep-set file
#   SYMLINKS.txt                                keep-set symlinks, "path -> target"
#   SHA256SUMS                                  digests of all of the above
# GitHub refuses a release asset of 2 GiB or more, hence the parts. Each part is a
# complete archive of its own, so one failed download is re-fetched alone. fetch
# uses a logged-in gh when there is one and otherwise curl plus a token that may
# read the private repository: taken from GH_TOKEN (or GITHUB_TOKEN), or asked for
# at a prompt when neither is set and stdin is a terminal. The token goes to
# api.github.com only: each asset is asked for there and downloaded from the signed
# storage URL it answers with. On the curl route a rerun resumes a partial file and
# skips complete ones. unpack checks everything against SHA256SUMS, extracts the
# parts at the repository root and re-verifies every file: what lands is what was
# packed.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TOOL=$ROOT/scripts/migration_keep_set.sh
REPO_SLUG=jialiangZ/offgrid-da-keep-set
MODE=${1:-}
DIR=${2:-}
MAX=${3:-1750000000}      # uncompressed bytes per part; gzip barely shrinks weights
ASSET_LIMIT=2000000000    # GitHub refuses assets of 2 GiB and above

die() { echo "ERROR: $*" >&2; exit 1; }

pack() {
  [ -n "$DIR" ] || die "usage: $0 pack OUT_DIR [MAX_PART_BYTES]"
  mkdir -p "$DIR"; DIR=$(cd "$DIR" && pwd)
  if [ "$DIR" = "$ROOT" ] || [[ "$DIR" == "$ROOT"/* ]]; then die "OUT_DIR must be outside the repository"; fi
  [ -z "$(git -C "$ROOT" status -s)" ] || die "uncommitted changes: commit first, the parts are named after HEAD"
  # A global, not a local: the EXIT trap runs after the function's scope is gone.
  WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
  "$TOOL" --list keep 2>/dev/null > "$WORK/keep.txt"

  : > "$WORK/files.txt"; : > "$WORK/links.txt"; : > "$DIR/SYMLINKS.txt"
  local f
  while IFS= read -r f; do
    if [ -L "$ROOT/$f" ]; then
      printf '%s -> %s\n' "$f" "$(readlink "$ROOT/$f")" >> "$DIR/SYMLINKS.txt"
      printf '%s\n' "$f" >> "$WORK/links.txt"       # archived as symlinks (tar does not follow them)
    elif [ -f "$ROOT/$f" ]; then
      printf '%s\n' "$f" >> "$WORK/files.txt"
    else
      die "neither a file nor a symlink: $f"
    fi
  done < "$WORK/keep.txt"
  tr '\n' '\0' < "$WORK/files.txt" > "$WORK/files0"
  (cd "$ROOT" && xargs -0 sha256sum < "$WORK/files0") | sort -k2 > "$DIR/MANIFEST.sha256"
  (cd "$ROOT" && du -b --apparent-size --files0-from="$WORK/files0") > "$WORK/sizes.txt"   # <size>\t<path>

  # Greedy partition in keep-list order; a single file never exceeds one part.
  # The per-part lists are NUL-terminated because tar reads them with --null.
  awk -F'\t' -v max="$MAX" '
    BEGIN { part = 1; sum = 0 }
    { if (sum > 0 && sum + $1 > max) { part++; sum = 0 }
      sum += $1; printf "%02d\t%s\n", part, $2 }' "$WORK/sizes.txt" > "$WORK/assign.txt"
  local n
  for n in $(cut -f1 "$WORK/assign.txt" | uniq); do
    awk -F'\t' -v p="$n" '$1 == p { print $2 }' "$WORK/assign.txt" | tr '\n' '\0' > "$WORK/part$n.0"
  done
  # The symlinks ride in the first part (an empty links.txt appends nothing).
  [ -s "$WORK/links.txt" ] && tr '\n' '\0' < "$WORK/links.txt" >> "$WORK/part01.0"

  local sha base list p
  sha=$(git -C "$ROOT" rev-parse --short=12 HEAD)
  base="offgrid-da-keep-set-$sha"
  rm -f "$DIR"/offgrid-da-keep-set-*.part*.tar.gz "$DIR/SHA256SUMS"
  for list in "$WORK"/part*.0; do
    n=${list##*/part}; n=${n%.0}
    tar -I 'gzip -1' -cf "$DIR/$base.part$n.tar.gz" -C "$ROOT" --null --no-recursion -T "$list"
  done
  for p in "$DIR/$base".part*.tar.gz; do
    [ "$(stat -c %s "$p")" -lt "$ASSET_LIMIT" ] \
      || die "$(basename "$p") is not below 2 GiB: pack again with a smaller MAX_PART_BYTES"
  done
  (cd "$DIR" && sha256sum "$base".part*.tar.gz MANIFEST.sha256 SYMLINKS.txt > SHA256SUMS)
  echo "packed the keep set of commit $sha into $DIR:"
  (cd "$DIR" && stat -c '%s %n' "$base".part*.tar.gz MANIFEST.sha256 SYMLINKS.txt SHA256SUMS \
     | awk '{printf "  %6.2f GB  %s\n", $1 / 1e9, $2}')
  echo "  $(wc -l < "$DIR/MANIFEST.sha256") files, $(wc -l < "$DIR/SYMLINKS.txt") symlinks"
}

unpack() {
  [ -n "$DIR" ] && [ -d "$DIR" ] || die "usage: $0 unpack PARTS_DIR  (the directory the release was downloaded to)"
  DIR=$(cd "$DIR" && pwd)
  [ -d "$ROOT/.git" ] || die "run this inside a git clone of offgrid-da"
  local f
  for f in SHA256SUMS MANIFEST.sha256 SYMLINKS.txt; do
    [ -f "$DIR/$f" ] || die "incomplete download: $f is missing from $DIR"
  done
  (cd "$DIR" && sha256sum -c --quiet SHA256SUMS) || die "a downloaded file fails its checksum: download it again"

  local parts=() p
  while IFS= read -r p; do parts+=("$p"); done \
    < <(find "$DIR" -maxdepth 1 -name 'offgrid-da-keep-set-*.part*.tar.gz' | sort)
  [ "${#parts[@]}" -gt 0 ] || die "no offgrid-da-keep-set-*.part*.tar.gz in $DIR"
  local first=${parts[0]##*/} sha
  sha=${first#offgrid-da-keep-set-}; sha=${sha%%.part*}
  for p in "${parts[@]}"; do
    case "${p##*/}" in
      "offgrid-da-keep-set-$sha".part*.tar.gz) ;;
      *) die "mixed packs in $DIR: ${p##*/} is not from keep-set-$sha" ;;
    esac
  done

  local bad n=0
  for p in "${parts[@]}"; do
    bad=$(tar -tzf "$p" | { grep -vE '^(outputs|experiments)/' || true; } | head -n 1)
    [ -z "$bad" ] || die "${p##*/} holds a path outside outputs/ and experiments/ ($bad): refusing to extract"
    tar -xzf "$p" -C "$ROOT"; n=$((n + 1))
  done
  (cd "$ROOT" && sha256sum -c --quiet "$DIR/MANIFEST.sha256") || die "extracted files differ from MANIFEST.sha256"
  local line path target
  while IFS= read -r line; do
    path=${line% -> *}; target=${line#* -> }
    { [ -L "$ROOT/$path" ] && [ "$(readlink "$ROOT/$path")" = "$target" ]; } || die "symlink mismatch: $path"
  done < "$DIR/SYMLINKS.txt"
  echo "UNPACKED: $n parts -> $(wc -l < "$DIR/MANIFEST.sha256") files and $(wc -l < "$DIR/SYMLINKS.txt") symlinks"
  echo "  verified against MANIFEST.sha256 and SYMLINKS.txt"
  echo "  keep set packed at commit $sha; this clone is at $(git -C "$ROOT" rev-parse --short=12 HEAD)"
  echo "next: .venv/bin/python scripts/migration_check_evidence.py   (LOST must be 0)"
}

fetch() {
  [ -n "$DIR" ] || die "usage: $0 fetch PARTS_DIR"
  mkdir -p "$DIR"; DIR=$(cd "$DIR" && pwd)
  local n=0 via_gh=0
  if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
    echo "using the logged-in gh (it downloads every asset again)"
    via_gh=1
    # gh refuses to overwrite an existing file instead of replacing it, so stale or
    # partial copies go first (only the release's own file names are touched).
    rm -f "$DIR"/offgrid-da-keep-set-*.part*.tar.gz "$DIR/MANIFEST.sha256" "$DIR/SYMLINKS.txt" "$DIR/SHA256SUMS"
    gh release download -R "$REPO_SLUG" -D "$DIR" -p '*'
  else
    local token="${GH_TOKEN:-${GITHUB_TOKEN:-}}"
    if [ -z "$token" ] && [ -t 0 ]; then
      # Ask here instead of relying on a two-step shell idiom: pasting the token onto
      # the command line once left GH_TOKEN unset and put the token into the history.
      # Read by this process only, it reaches neither the history nor the environment.
      read -r -s -p "GitHub token for $REPO_SLUG (Contents: read; not echoed): " token || token=""
      echo
    fi
    [ -n "$token" ] || die "no logged-in gh and no token. Create a fine-grained token with
  Contents: read-only on $REPO_SLUG (https://github.com/settings/personal-access-tokens/new),
  then rerun this command in a terminal and paste it when asked (or set GH_TOKEN)."
    command -v curl >/dev/null 2>&1 || die "curl is needed (it was not found on PATH)"
    # Only the API accepts a token for a private repository: the github.com/.../releases/download/
    # addresses answer 404 whatever headers are sent. The API lists the assets and, asked for
    # octet-stream, answers a 302 to a signed storage URL, which is then fetched without the token.
    local api="https://api.github.com/repos/$REPO_SLUG/releases/latest"
    local auth=(-H "Authorization: Bearer $token" -H "Accept: application/vnd.github+json")
    WORK=$(mktemp -d); trap 'rm -rf "$WORK"' EXIT
    curl -fsS "${auth[@]}" "$api" | tr -d '\n' \
      | grep -o '"url": *"[^"]*",[^{}]*"name": *"[^"]*"' \
      | sed -E 's/"url": *"([^"]*)",.*"name": *"([^"]*)"/\2 \1/' > "$WORK/assets.txt" \
      || die "could not list the release assets: is the token valid and allowed to read $REPO_SLUG?"
    local want name url code loc
    # asset_api <name> -> API url of that asset
    asset_api() { awk -v n="$1" '$1 == n { print $2; exit }' "$WORK/assets.txt"; }
    # get <name>: into DIR, resuming a partial file, token to api.github.com only
    get() {
      url=$(asset_api "$1"); [ -n "$url" ] || die "$1 is not an asset of the latest release"
      read -r code loc <<< "$(curl -sS -o "$WORK/body" -w '%{http_code} %{redirect_url}' \
        -H "Authorization: Bearer $token" -H "Accept: application/octet-stream" "$url")" \
        || die "could not request $1"
      if [ -n "$loc" ]; then
        curl -fL --retry 5 --retry-delay 3 -C - -o "$DIR/$1" "$loc" || die "download of $1 failed: rerun the same command, it resumes"
      elif [ "$code" = 200 ]; then
        mv "$WORK/body" "$DIR/$1"
      else
        die "unexpected answer for $1: HTTP $code"
      fi
    }
    get SHA256SUMS
    while read -r want name; do
      [ -n "$name" ] || continue
      if [ -f "$DIR/$name" ] && [ "$(sha256sum < "$DIR/$name" | cut -d' ' -f1)" = "$want" ]; then
        echo "  present  $name"
        continue
      fi
      get "$name"
      echo "  fetched  $name"
      n=$((n + 1))
    done < <(awk '{print $1, $2}' "$DIR/SHA256SUMS")
  fi
  (cd "$DIR" && sha256sum -c --quiet SHA256SUMS) || die "a downloaded file fails its checksum: rerun the same command"
  if [ "$via_gh" = 1 ]; then
    echo "FETCHED: $(wc -l < "$DIR/SHA256SUMS") files verified against SHA256SUMS in $DIR"
  else
    echo "FETCHED: $(wc -l < "$DIR/SHA256SUMS") files verified against SHA256SUMS in $DIR ($n downloaded in this run)"
  fi
  echo "next: $0 unpack $DIR"
}

case "$MODE" in
  pack) pack ;;
  fetch) fetch ;;
  unpack) unpack ;;
  *) sed -n '5,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
