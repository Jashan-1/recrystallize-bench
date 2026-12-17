#!/usr/bin/env bash
# Mirror results/ and data/train/ to an rclone remote (e.g. another Google account's Drive).
#   bash colab/sync.sh restore   # session start: pull everything back
#   bash colab/sync.sh push      # upload now
#   bash colab/sync.sh loop      # push every 5 minutes (run in the background)
# Deletes on the remote are permanent (--drive-use-trash=false), so old mid-run saves never fill the trash.
set -u
REMOTE="${REMOTE:-bdrive:recrystallize-bench}"
# Run detached from the notebook's terminal, logging to a file, 4 transfers: the foreground, 8-transfer,
# --fast-list version disconnected the Colab runtime; this form is the one that ran cleanly there.
# SYNC_LOG / RCLONE_LOG_LEVEL override where and how much is logged (e.g. RCLONE_LOG_LEVEL=DEBUG to diagnose).
LOG="${SYNC_LOG:-/tmp/rclone.log}"
export RCLONE_LOG_LEVEL="${RCLONE_LOG_LEVEL:-INFO}"
exec < /dev/null
FLAGS=(--drive-use-trash=false --checksum --transfers 4 --log-file="$LOG" --stats 10s)
# Pushes mirror local onto the remote with permanent deletes, so they only run after a restore succeeded
# on this machine: otherwise an empty local results/ would wipe the remote.
RESTORED=/tmp/recrystallize_restored

log() { echo "$(date '+%Y/%m/%d %H:%M:%S') SYNC  : $*" >> "$LOG"; }

pull() {  # exit 3 = remote folder doesn't exist yet (first session); anything else nonzero is a real failure
  log "pull $1 -> $2: start"
  rclone copy "$1" "$2" "${FLAGS[@]}"; local rc=$?
  log "pull $1 -> $2: rclone exit $rc"
  [ $rc -eq 0 ] || [ $rc -eq 3 ] || { tail -5 "$LOG"; echo "RESTORE FAILED ($1, exit $rc): not syncing, rerun the cell"; exit 1; }
}

push() {
  [ -f "$RESTORED" ] || { echo "$(date +%H:%M) no successful restore on this machine: refusing to push"; return 1; }
  # A save's COMPLETE marker goes up only after a full pass has uploaded that save's files, so a
  # disconnect mid-upload can never leave a marked-but-partial save on the remote.
  local markers
  markers=$(cd results 2>/dev/null && find . -path '*checkpoint-*' -name COMPLETE)
  log "push: start"
  rclone sync results "$REMOTE/results" --exclude "**/COMPLETE" --delete-excluded "${FLAGS[@]}"; log "push results: rclone exit $?"
  rclone sync data/train "$REMOTE/data_train" "${FLAGS[@]}"; log "push data_train: rclone exit $?"
  for m in $markers; do
    [ -f "results/$m" ] && rclone copyto "results/$m" "$REMOTE/results/$m" "${FLAGS[@]}"
  done
  echo "$(date +%H:%M) synced to $REMOTE"
}

case "${1:-}" in
  restore) log "restore: start ($(rclone version 2>/dev/null | head -1), REMOTE=$REMOTE)"
           mkdir -p results data/train
           pull "$REMOTE/results" results
           pull "$REMOTE/data_train" data/train
           touch "$RESTORED"; log "restore: done"
           echo "restored from $REMOTE" ;;
  push) push ;;
  loop) while true; do push; sleep 300; done ;;
  *) echo "usage: $0 restore|push|loop"; exit 2 ;;
esac
