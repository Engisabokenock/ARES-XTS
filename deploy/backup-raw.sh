#!/usr/bin/env bash
# Nightly copy of completed raw recordings to object storage (any rclone remote:
# S3, Cloudflare R2, Backblaze B2, GCS, ...). Run after 00:00 UTC.
#
#   ARES_DATA_DIR       local data directory (default /srv/ares/data)
#   ARES_BACKUP_REMOTE  rclone destination, e.g. r2:ares-xts-raw
set -euo pipefail

DATA_DIR="${ARES_DATA_DIR:-/srv/ares/data}"
REMOTE="${ARES_BACKUP_REMOTE:?set ARES_BACKUP_REMOTE to an rclone remote path, e.g. r2:ares-xts-raw}"
TODAY="$(date -u +%F)"

if [[ ! -d "$DATA_DIR/raw" ]]; then
  echo "no recordings under $DATA_DIR/raw" >&2
  exit 1
fi

# Today's file is still being written; it goes up tomorrow night, once complete.
# --immutable refuses to overwrite a remote file that differs: raw days never change.
rclone copy "$DATA_DIR/raw" "$REMOTE/raw" \
  --exclude "**/${TODAY}.ndjson.gz" --immutable --checksum --log-level INFO

# Fail loudly unless every completed local day is present remotely with the same hash.
rclone check "$DATA_DIR/raw" "$REMOTE/raw" --exclude "**/${TODAY}.ndjson.gz" --one-way --checksum
echo "backup of $DATA_DIR/raw to $REMOTE/raw verified (excluding $TODAY)"
