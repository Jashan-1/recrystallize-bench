#!/usr/bin/env bash
# Diagnose the restore step: runs `sync.sh restore` in the background with rclone's DEBUG log, samples
# memory/disk/rclone size every 2 s, and streams all of it into the cell. Colab keeps a cell's output
# after a disconnect, so the last lines shown are the state just before the runtime died.
# Logs also stay in /content/diag/ (readable after reconnecting only if the same machine survived).
#   !bash colab/diagnose_restore.sh
set -u
D=/content/diag
mkdir -p "$D"; : > "$D/rclone.log"; : > "$D/monitor.log"; : > "$D/restore.out"

echo "== machine"; nproc; free -m; df -h /content | tail -1; rclone version | head -1

(while true; do
  echo "$(date +%T) MON   : mem $(free -m | awk 'NR==2{print $3"MB used, "$7"MB avail"}')" \
       "| disk $(df -h /content | awk 'NR==2{print $3" used, "$4" free"}')" \
       "| rclone $(ps -C rclone -o rss= | awk '{s+=$1} END{printf "%dMB", s/1024}') rss" \
       "| load $(cut -d' ' -f1 /proc/loadavg)"
  sleep 2
done) >> "$D/monitor.log" 2>&1 &
MON=$!

SYNC_LOG="$D/rclone.log" RCLONE_LOG_LEVEL=DEBUG nohup bash colab/sync.sh restore > "$D/restore.out" 2>&1 &
PID=$!
echo "== restore running (pid $PID); streaming logs"
tail -q -n +1 -f "$D/monitor.log" "$D/rclone.log" "$D/restore.out" --pid=$PID
wait $PID; RC=$?
kill $MON 2>/dev/null
echo "== restore exit=$RC"; cat "$D/restore.out"
echo "== kernel messages (OOM kills show here, if visible)"; dmesg 2>/dev/null | tail -5
