// ARES-XTS gateway entry point.
//
//   npm run record -- --venue mainnet --symbol BTCUSDT --out ../data/raw
//   npm run record -- --venue mock --duration-s 60
//
// Recording needs no API keys: it only reads public market data.

import { argValue, loadBaseConfig, parseRecordArgs } from './config.ts';
import { EngineLink } from './engineLink.ts';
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

const [command, ...rest] = process.argv.slice(2);
const fail = (err: unknown): void => {
  console.error(err);
  process.exitCode = 1;
};
if (command === 'record') {
  record(rest).catch(fail);
} else if (command === 'link-selftest') {
  linkSelftest(rest).catch(fail);
} else {
  console.log(
    'usage: tsx src/index.ts record [--venue mock|testnet|mainnet] [--symbol BTCUSDT] [--out DIR] [--duration-s N]\n' +
      '         [--flush-s 60] [--checkpoint-s 600] [--exit-if-silent-s 300]\n' +
      '         mock only: [--fast] [--seed N] [--start-ms MS] [--drop-steps 400,900]',
  );
  process.exitCode = command ? 1 : 0;
}
