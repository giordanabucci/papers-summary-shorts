#!/usr/bin/env zsh
set -euo pipefail

PROJECT_DIR="/Volumes/Grogu-256/projects/papers-summary-shorts"
MOUNT_POINT="/Volumes/Grogu-256"

if [ ! -d "$MOUNT_POINT" ]; then
  echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] External drive $MOUNT_POINT not mounted. Skipping run."
  exit 0
fi

cd "$PROJECT_DIR"
mkdir -p logs

echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Starting scheduled buffer fill..." >> logs/scheduler.log
"$PROJECT_DIR/.venv/bin/python" main.py --fill-buffer >> logs/scheduler.log 2>&1
echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] Finished scheduled run." >> logs/scheduler.log
