# ARES-XTS market-data recorder. Build from the repository root:
#   docker build -f deploy/recorder.Dockerfile -t ares-xts-recorder .
FROM node:22-slim

WORKDIR /app/gateway
COPY gateway/package.json gateway/package-lock.json ./
# tsx runs the TypeScript sources directly; it is a dev dependency, so include dev deps.
RUN npm ci --include=dev --no-audit --no-fund
COPY gateway/tsconfig.json ./
COPY gateway/src ./src

# Runs as the image's unprivileged "node" user (uid 1000): the mounted data
# directory must be writable by uid 1000.
USER node
VOLUME ["/data"]

# Node is PID 1 and handles SIGTERM: it stops the stream and closes the gzip
# file cleanly before exiting. A long silence exits with code 2 so the
# restart policy brings up a fresh process.
ENTRYPOINT ["node", "node_modules/tsx/dist/cli.mjs", "src/index.ts", "record"]
CMD ["--venue", "mainnet", "--symbol", "BTCUSDT", "--out", "/data/raw"]
