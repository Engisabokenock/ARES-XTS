// ARES-XTS gateway entry point.
//
//   npm run record -- --venue mainnet --symbol BTCUSDT --out ../data/raw
//   npm run record -- --venue mock --duration-s 60
//
// Recording needs no API keys: it only reads public market data.
//
//   npm run execute -- --venue testnet --orders on     # engine link + market data + order execution
//   npm run execute -- --venue mock --orders on        # the same against the in-process mock venue
//        [--order-retain-s 3600]  how long finished orders stay resolvable for late reports
//        mock only: [--mock-maker-fee 0.001] [--mock-taker-fee 0.001] [--mock-step-ms 100] [--mock-history 20000] [--port 0]
//
// Orders are off unless --orders on (or ARES_ORDERS=on); mainnet orders also need
// ALLOW_MAINNET_ORDERS=I_UNDERSTAND_REAL_MONEY. Market data and orders always come
// from the same venue. Keys: BINANCE_<TESTNET|MAINNET>_API_KEY + _API_SECRET
// (or _PRIVATE_KEY_PEM / _PRIVATE_KEY_FILE for Ed25519), from the environment only.

import { readFileSync } from 'node:fs';

import { VENUES } from './binance/client.ts';
import { argValue, loadBaseConfig, parseRecordArgs } from './config.ts';
import { EngineLink, type EngineOrder } from './engineLink.ts';
import { MarketFeed } from './marketFeed.ts';
import { MockVenue } from './mock/venueServer.ts';
import { ExecutionGateway } from './orders/executionGateway.ts';
import { orderPermission } from './orders/permission.ts';
import { HmacSigner, signerFromEnv } from './orders/signing.ts';
import { WS_API } from './orders/userDataStream.ts';
import { fetchDepthSnapshot, type LiveVenue } from './binance/client.ts';
import { BinanceSource } from './market-data/binanceSource.ts';
import { MockSource } from './market-data/mockSource.ts';
import type { MarketSource } from './market-data/source.ts';
import { monoNs, type WireMessage } from './protocol.ts';
import { RecordSession } from './recorder/recordSession.ts';

// Cross-language contract check (strategy/tests/test_protocol.py): serve the
// engine link, send one message of each market-data type, acknowledge places
// once, answer cancel_all, then report "selftest done".
async function linkSelftest(argv: string[]): Promise<void> {
  const base = loadBaseConfig();
  const t = (): number => Date.now();
  const stamp = (): Pick<WireMessage, 'v' | 'ts' | 'rts' | 'lat'> => ({ v: 1, ts: t(), rts: t(), lat: [monoNs()] });
  const open: string[] = [];
  const link: EngineLink = new EngineLink({
    host: base.wire.host,
    port: Number(argValue(argv, 'port') ?? base.wire.port),
    heartbeatMs: base.wire.heartbeat_s * 1000,
    missedHeartbeats: base.wire.missed_heartbeats,
    onConnect: () => {
      link.send({
        ...stamp(),
        type: 'status',
        connected: true,
        venue: 'selftest',
        symbol: base.symbol,
        message: 'hello',
      });
      link.send({
        ...stamp(),
        type: 'snapshot',
        lastUpdateId: 1,
        bids: [['67000.01', '0.5']],
        asks: [['67000.02', '0.4']],
      });
      link.send({ ...stamp(), type: 'depth', bids: [['67000.01', '0']], asks: [['67000.03', '0.7']] });
      link.send({ ...stamp(), type: 'trade', price: '67000.02', qty: '0.01', side: 1 });
    },
    onOrder: (msg) => {
      if (msg.type === 'place') {
        open.push(msg.clientId);
        link.send({
          ...stamp(),
          type: 'order_ack',
          clientId: msg.clientId,
          exchangeId: String(open.length),
          status: 'NEW',
        });
      } else if (msg.type === 'cancel_all') {
        for (const id of open.splice(0))
          link.send({ ...stamp(), type: 'cancel_ack', clientId: id, reason: 'cancel_all' });
        link.send({ ...stamp(), type: 'heartbeat' });
        link.send({
          ...stamp(),
          type: 'status',
          connected: true,
          venue: 'selftest',
          symbol: base.symbol,
          message: 'selftest done',
        });
      }
    },
    onEngineLost: (reason) => console.error(`engine lost: ${reason}`),
    onProtocolError: (err) => console.error(`protocol error: ${err}`),
  });
  const port = await link.start();
  console.log(`listening ${port}`);
  await new Promise<void>((resolve) => {
    process.once('SIGTERM', resolve);
    process.once('SIGINT', resolve);
    setTimeout(resolve, 60_000).unref();
  });
  await link.stop();
}

async function record(argv: string[]): Promise<void> {
  const cfg = parseRecordArgs(argv);
  let finish: (code?: number) => void = () => {};
  const finished = new Promise<number>((resolve) => (finish = (code = 0) => resolve(code)));

  const source: MarketSource =
    cfg.venue === 'mock'
      ? new MockSource({
          symbol: cfg.symbol,
          seed: cfg.seed,
          startMs: cfg.startMs ?? Date.now(),
          realtime: !cfg.fast,
          dropSteps: cfg.dropSteps,
          maxSteps: cfg.durationS !== null ? Math.round(cfg.durationS * 10) : Infinity,
          onFinish: () => finish(),
        })
      : new BinanceSource(
          cfg.venue,
          cfg.symbol,
          {
            watchdogMs: cfg.watchdogS * 1000,
            minBackoffMs: cfg.backoffMinS * 1000,
            maxBackoffMs: cfg.backoffMaxS * 1000,
          },
          cfg.snapshotLimit,
        );

  const session = new RecordSession(source, {
    dir: cfg.outDir,
    symbol: cfg.symbol,
    flushMs: cfg.flushS * 1000,
    checkpointMs: cfg.checkpointS * 1000,
  });
  console.log(`recording ${cfg.symbol} from ${cfg.venue} into ${cfg.outDir}`);
  session.start();

  const report = setInterval(() => {
    const s = session.stats;
    console.log(
      `depth ${s.depth}  trades ${s.trades}  syncs ${s.syncs}  gaps ${s.gaps}  checkpoints ${s.checkpoints}  ` +
        `disconnects ${s.disconnects}  book ${session.sync.state}`,
    );
  }, 60_000);
  report.unref();

  // Last line of defence for an unattended recorder: if no depth event has
  // arrived for a long time despite reconnects, exit non-zero and let the
  // supervisor (Docker or systemd) start a fresh process.
  if (cfg.venue !== 'mock' && cfg.exitIfSilentS > 0) {
    const silence = setInterval(() => {
      if (Date.now() - session.lastDepthWallMs > cfg.exitIfSilentS * 1000) {
        console.error(`no depth event for ${cfg.exitIfSilentS} s; exiting for a restart`);
        finish(2);
      }
    }, 10_000);
    silence.unref();
  }

  if (cfg.durationS !== null && cfg.venue !== 'mock') setTimeout(() => finish(), cfg.durationS * 1000);
  process.once('SIGINT', () => finish());
  process.once('SIGTERM', () => finish());

  const code = await finished;
  clearInterval(report);
  await session.stop();
  const s = session.stats;
  console.log(
    `stopped: ${s.depth} depth events, ${s.trades} trades, ${s.gaps} gaps, ${s.syncs} syncs, ${s.checkpoints} checkpoints`,
  );
  process.exitCode = code;
}

async function execute(argv: string[]): Promise<void> {
  // An optional positive number flag (an integer when asked); absent means the default.
  const positive = (name: string, integer = false): number | undefined => {
    const v = argValue(argv, name);
    if (v === undefined) return undefined;
    const x = Number(v);
    if (!Number.isFinite(x) || x <= 0 || (integer && !Number.isInteger(x)))
      throw new Error(`--${name} must be a positive ${integer ? 'integer' : 'number'}`);
    return x;
  };
  const retainS = positive('order-retain-s');
  const base = loadBaseConfig();
  const venue = argValue(argv, 'venue') ?? process.env.ARES_MARKET_DATA ?? 'mock';
  if (!['mock', 'testnet', 'mainnet'].includes(venue)) throw new Error(`unknown venue: ${venue}`);
  const symbol = (argValue(argv, 'symbol') ?? base.symbol).toUpperCase();
  const perm = orderPermission(venue, argv, process.env);
  console.log(`execute: ${symbol} on ${venue}; ${perm.why}`);
  const now = (): number => Date.now();

  let gw: ExecutionGateway | null = null;
  const link: EngineLink = new EngineLink({
    host: base.wire.host,
    port: Number(argValue(argv, 'port') ?? base.wire.port),
    heartbeatMs: base.wire.heartbeat_s * 1000,
    missedHeartbeats: base.wire.missed_heartbeats,
    onOrder: (msg: EngineOrder) => {
      if (gw) {
        void gw.handle(msg);
        return;
      }
      // Orders off: answer every request so the engine never waits on the gateway.
      const t = now();
      if (msg.type === 'place' || msg.type === 'replace' || msg.type === 'market') {
        link.send({ v: 1, ts: t, rts: t, lat: [], type: 'order_reject', clientId: msg.clientId, reason: perm.why });
      } else if (msg.type === 'cancel') {
        link.send({
          v: 1,
          ts: t,
          rts: t,
          lat: [],
          type: 'cancel_ack',
          clientId: msg.clientId,
          reason: 'unknown order',
        });
      }
    },
    onEngineLost: (reason) => {
      console.error(`engine lost: ${reason}`);
      if (gw) void gw.engineLost(reason);
    },
    onConnect: () => {
      console.log('engine connected');
      if (gw) void gw.engineConnected();
    },
    onProtocolError: (err) => console.error(`protocol error from the engine: ${err}`),
  });

  let mock: MockVenue | null = null;
  const feed = new MarketFeed({
    venue,
    symbol,
    fetchSnapshot: () =>
      mock ? mock.source.fetchSnapshot() : fetchDepthSnapshot(venue as LiveVenue, symbol, base.recorder.snapshot_limit),
    send: (m) => void link.send(m),
    log: (m) => console.error(m),
  });
  let source: BinanceSource | null = null;
  let restUrl: string;
  let wsUrl: string;
  if (venue === 'mock') {
    const fee = (name: string): number | undefined => {
      const v = argValue(argv, name);
      if (v === undefined) return undefined;
      const x = Number(v);
      if (!Number.isFinite(x) || x < 0 || x > 0.01) throw new Error(`--${name} must be a fee rate in [0, 0.01]`);
      return x;
    };
    mock = new MockVenue({
      apiKey: 'mock-key',
      apiSecret: 'mock-secret',
      symbol,
      stepMs: Number(argValue(argv, 'mock-step-ms') ?? 100),
      makerFee: fee('mock-maker-fee'),
      takerFee: fee('mock-taker-fee'),
      history: positive('mock-history', true),
      market: feed,
    });
    ({ restUrl, wsUrl } = await mock.start());
  } else {
    restUrl = VENUES[venue as LiveVenue].rest;
    wsUrl = WS_API[venue as LiveVenue];
    source = new BinanceSource(
      venue as LiveVenue,
      symbol,
      {
        watchdogMs: base.recorder.watchdog_s * 1000,
        minBackoffMs: base.recorder.backoff_min_s * 1000,
        maxBackoffMs: base.recorder.backoff_max_s * 1000,
      },
      base.recorder.snapshot_limit,
    );
  }

  const port = await link.start();
  console.log(`engine link listening on ${base.wire.host}:${port}`);
  if (perm.allowed) {
    const signer =
      venue === 'mock'
        ? new HmacSigner('mock-key', 'mock-secret')
        : signerFromEnv(`BINANCE_${venue.toUpperCase()}`, process.env, (p) => readFileSync(p, 'utf8'));
    gw = new ExecutionGateway({
      symbol,
      restUrl,
      wsUrl,
      signer,
      cfg: base.gateway,
      orderRetainMs: retainS === undefined ? undefined : retainS * 1000,
      toEngine: (m) => link.send(m),
      log: (m) => console.log(`[orders] ${m}`),
    });
    const report = await gw.start();
    console.log(`orders ready: ${report.open} open at start, ${report.cancelled.length} cancelled`);
  }
  source?.start(feed);

  await new Promise<void>((resolve) => {
    process.once('SIGINT', resolve);
    process.once('SIGTERM', resolve);
  });
  console.log('stopping: cancelling open orders');
  feed.stop();
  source?.stop();
  if (gw) await gw.stop(true);
  await link.stop();
  if (mock) await mock.stop();
}

const [command, ...rest] = process.argv.slice(2);
const fail = (err: unknown): void => {
  console.error(err);
  process.exitCode = 1;
};
if (command === 'record') {
  record(rest).catch(fail);
} else if (command === 'execute') {
  execute(rest).catch(fail);
} else if (command === 'link-selftest') {
  linkSelftest(rest).catch(fail);
} else {
  console.log(
    'usage: tsx src/index.ts record [--venue mock|testnet|mainnet] [--symbol BTCUSDT] [--out DIR] [--duration-s N]\n' +
      '         [--flush-s 60] [--checkpoint-s 600] [--exit-if-silent-s 300]\n' +
      '         mock only: [--fast] [--seed N] [--start-ms MS] [--drop-steps 400,900]\n' +
      '       tsx src/index.ts execute [--venue mock|testnet|mainnet] [--orders on] [--symbol BTCUSDT] [--port N]',
  );
  process.exitCode = command ? 1 : 0;
}
