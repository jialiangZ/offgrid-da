#!/bin/bash
# Run a command under a per-run-directory lock.
#
# Two launchers can legitimately want the same arm at the same time (the main
# driver and an opportunistic helper using a spare GPU). Since every runner is
# resumable and idempotent, the correct behaviour for the second launcher is to
# skip the arm and let the first one finish, rather than to have two processes
# writing the same per-cycle npz files.
#
# usage: run_locked.sh <lock-name> <command...>
# exit: 0 if the command ran, 3 if another process already holds the lock
set -u
NAME=$1; shift
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
LOCK_DIR=$ROOT/outputs/traditional_da_v1/.locks
mkdir -p "$LOCK_DIR"
exec 9>>"$LOCK_DIR/$NAME.lock"
if ! flock -n 9; then
  echo "$(date -Is) $NAME busy (held by another launcher); skipping"
  exit 3
fi
"$@"
