# Deploying the recorder (M1)

The recorder goes on a small cloud server first, alone, so data accumulates
while everything else is still being built. It reads public Binance market data
only: no API keys on the server.

**Server:** any Linux VM with 1 vCPU, 1 GB RAM and 20 GB disk is enough. One
BTCUSDT day is about 240 MB compressed (measured from live runs: ~140 KB per 50 s). Pick a region with a good route to
Binance (Tokyo or Singapore, for example).

## 1. Prepare the host

```bash
sudo apt-get update && sudo apt-get install -y chrony git   # chrony: accurate clock, needed for latency and drift numbers
sudo mkdir -p /srv/ares/data && sudo chown -R 1000:1000 /srv/ares/data   # the container runs as uid 1000
git clone <your repo> /opt/ares-xts
```

## 2a. Run with Docker (recommended)

```bash
cd /opt/ares-xts/deploy
ARES_DATA_DIR=/srv/ares/data docker compose -f docker-compose.recorder.yml up -d --build
docker compose -f docker-compose.recorder.yml logs -f       # a status line every minute
```

`restart: unless-stopped` brings the recorder back after a crash or reboot. If
no depth event arrives for 5 minutes despite reconnects, the process exits with
code 2 and Docker starts a fresh one.

## 2b. Or run with systemd

```bash
sudo useradd --system --home /opt/ares-xts ares && sudo chown -R ares /opt/ares-xts /srv/ares/data
cd /opt/ares-xts/gateway && sudo -u ares npm ci --include=dev
sudo cp /opt/ares-xts/deploy/systemd/ares-recorder.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now ares-recorder
journalctl -u ares-recorder -f
```

## 3. Nightly backup to object storage

`backup-raw.sh` copies every completed day (never today's open file) to any
rclone remote, refuses to overwrite a remote file that differs, then verifies
every file by checksum.

```bash
sudo apt-get install -y rclone
sudo -u ares rclone config                     # create a remote, e.g. "r2" for Cloudflare R2 or "s3" for AWS
sudo mkdir -p /etc/ares && sudo tee /etc/ares/backup.env >/dev/null <<'EOF'
ARES_DATA_DIR=/srv/ares/data
ARES_BACKUP_REMOTE=r2:ares-xts-raw
EOF
sudo cp /opt/ares-xts/deploy/systemd/ares-backup.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now ares-backup.timer
sudo systemctl start ares-backup.service && journalctl -u ares-backup -n 20   # run once now to test
```

With Docker, the backup still runs on the host: the timer reads the same
`/srv/ares/data` directory the container writes.

## 4. Daily check

Copy (or sync) `data/raw` to a research machine, then:

```bash
cd strategy
python -m ares convert          # replays each day, verifies every 10-minute checkpoint
python -m ares quality          # M1 gate: 7 consecutive days, < 0.1% lost, all checkpoints matched
```

## What was tested

- The image builds; the container records live BTCUSDT, and `docker stop` ends
  it with exit code 0, a final `stop` record and an intact gzip file.
- `backup-raw.sh` ran inside the official rclone image against a local
  directory as the remote: it copied only the completed day and verified it.
- Not tested here: a real cloud bucket, a real VM reboot, and the systemd units.
