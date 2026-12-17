#!/usr/bin/env bash
# Mirror results/ and data/train/ to an rclone remote (e.g. another Google account's Drive).
#   bash colab/sync.sh restore   # session start: pull everything back
#   bash colab/sync.sh push      # upload now
#   bash colab/sync.sh loop      # push every 5 minutes (run in the background)
# Deletes on the remote are permanent (--drive-use-trash=false), so old mid-run saves never fill the trash.
set -u
REMOTE="${REMOTE:-bdrive:recrystallize-bench}"
FLAGS=(--drive-use-trash=false --checksum --transfers 8 --fast-list)

push() {
  # A save's COMPLETE marker goes up only after a full pass has uploaded that save's files, so a
  # disconnect mid-upload can never leave a marked-but-partial save on the remote.
  local markers
  markers=$(cd results 2>/dev/null && find . -path '*checkpoint-*' -name COMPLETE)
  rclone sync results "$REMOTE/results" --exclude "**/COMPLETE" --delete-excluded "${FLAGS[@]}"
  rclone sync data/train "$REMOTE/data_train" "${FLAGS[@]}"
  for m in $markers; do
    [ -f "results/$m" ] && rclone copyto "results/$m" "$REMOTE/results/$m" "${FLAGS[@]}"
  done
  echo "$(date +%H:%M) synced to $REMOTE"
}

case "${1:-}" in
  restore) mkdir -p results data/train
           rclone copy "$REMOTE/results" results "${FLAGS[@]}"
           rclone copy "$REMOTE/data_train" data/train "${FLAGS[@]}"
           echo "restored from $REMOTE" ;;
  push) push ;;
  loop) while true; do push; sleep 300; done ;;
  *) echo "usage: $0 restore|push|loop"; exit 2 ;;
esac
