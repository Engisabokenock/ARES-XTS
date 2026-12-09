// Safety rails and edges around execution: who may send orders, the market feed
// to the engine, and reconnecting streams whose handshake is refused.

import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { test } from 'node:test';

import { MarketFeed } from '../marketFeed.ts';
import { MockSource } from '../market-data/mockSource.ts';
import { ReconnectingStream } from '../market-data/websocket.ts';
import { MAINNET_CONSENT, orderPermission } from '../orders/permission.ts';
import { HmacSigner } from '../orders/signing.ts';
import { UserDataStream } from '../orders/userDataStream.ts';
import { validateMessage, type WireMessage } from '../protocol.ts';
import { loadBaseConfig } from '../config.ts';

test('orders are off by default; mainnet needs the consent string', () => {
  assert.equal(orderPermission('testnet', [], {}).allowed, false);
  assert.equal(orderPermission('testnet', ['--orders', 'on'], {}).allowed, true);
  assert.equal(orderPermission('testnet', [], { ARES_ORDERS: 'on' }).allowed, true);
  assert.equal(orderPermission('mainnet', ['--orders', 'on'], {}).allowed, false);
  assert.equal(orderPermission('mainnet', ['--orders', 'on'], { ALLOW_MAINNET_ORDERS: 'yes' }).allowed, false);
  assert.equal(orderPermission('mainnet', ['--orders', 'on'], { ALLOW_MAINNET_ORDERS: MAINNET_CONSENT }).allowed, true);
});

test('config/base.json carries a valid gateway section', () => {
  const g = loadBaseConfig().gateway;
  assert.ok(g.rate_soft_fraction < g.rate_cancel_fraction && g.rate_cancel_fraction <= 1);
  assert.ok(g.user_data_timeout_s > 0 && g.reconcile_ack_timeout_s > 0);
});

test('market feed: nothing before sync, then snapshot, depth and trades; a gap goes unusable and resyncs', async () => {
  const sent: WireMessage[] = [];
  const src = new MockSource({ seed: 3, maxSteps: 400, dropSteps: [200] });
  const feed = new MarketFeed({
    venue: 'mock',
    symbol: 'BTCUSDT',
    fetchSnapshot: () => src.fetchSnapshot(),
    send: (m) => sent.push(m),
    retryMs: 1,
  });
  await new Promise<void>((resolve) => {
    src.start({
      onOpen: () => feed.onOpen(),
      onClose: (r) => feed.onClose(r),
      onWatchdog: () => feed.onWatchdog(),
      onDepth: (ev) => feed.onDepth(ev),
      onTrade: (ev) => feed.onTrade(ev),
    });
    const t = setInterval(() => {
      if (src.step >= 400) {
        clearInterval(t);
        resolve();
      }
    }, 5);
  });
  assert.ok(sent.every((m) => validateMessage(m) === null));
  const firstSnap = sent.findIndex((m) => m.type === 'snapshot');
  assert.ok(firstSnap > 0);
  assert.ok(sent.slice(0, firstSnap).every((m) => m.type === 'status' && !m.connected)); // nothing usable before the book is whole
  assert.equal(feed.stats.gaps, 1);
  assert.equal(feed.stats.snapshots, 2); // initial sync + resync after the gap
  const gapAt = sent.findIndex((m) => m.type === 'status' && m.message.includes('gap'));
  const resync = sent.findIndex((m, i) => i > gapAt && m.type === 'snapshot');
  assert.ok(gapAt > firstSnap && resync > gapAt);
  assert.ok(sent.slice(gapAt + 1, resync).every((m) => m.type !== 'depth' && m.type !== 'trade'));
  // The engine's book equals the exchange's: rebuild it from the messages and compare at the end.
  const book = { b: new Map<string, string>(), a: new Map<string, string>() };
  for (const m of sent) {
    if (m.type === 'snapshot') {
      book.b = new Map(m.bids.map(([p, q]) => [Number(p).toFixed(2), q]));
      book.a = new Map(m.asks.map(([p, q]) => [Number(p).toFixed(2), q]));
    } else if (m.type === 'depth') {
      for (const [side, levels] of [
        [book.b, m.bids],
        [book.a, m.asks],
      ] as const) {
        for (const [p, q] of levels) {
          if (Number(q) === 0) side.delete(Number(p).toFixed(2));
          else side.set(Number(p).toFixed(2), q);
        }
      }
    }
  }
  const truth = src.snapshot();
  assert.deepEqual(new Set(book.b.keys()), new Set(truth.bids.map(([p]) => Number(p).toFixed(2))));
  assert.deepEqual(new Set(book.a.keys()), new Set(truth.asks.map(([p]) => Number(p).toFixed(2))));
});

// A server that refuses every WebSocket upgrade (as a venue does under maintenance).
async function refusingServer(): Promise<{ url: string; attempts: () => number; close: () => Promise<void> }> {
  let n = 0;
  const s = createServer((_q, r) => r.end());
  s.on('upgrade', (_req, sock) => {
    n += 1;
    sock.end('HTTP/1.1 503 Service Unavailable\r\n\r\n');
  });
  await new Promise<void>((r) => s.listen(0, '127.0.0.1', r));
  const addr = s.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;
  return { url: `ws://127.0.0.1:${port}/`, attempts: () => n, close: () => new Promise((r) => s.close(() => r())) };
}

test('a refused handshake does not recurse or crash: both streams back off and retry', async () => {
  const srv = await refusingServer();
  const md = new ReconnectingStream(
    srv.url,
    { onOpen: () => {}, onMessage: () => {}, onClose: () => {}, onWatchdog: () => {} },
    {
      watchdogMs: 10_000,
      minBackoffMs: 10,
      maxBackoffMs: 20,
    },
  );
  let downs = 0;
  const ud = new UserDataStream({
    url: srv.url,
    signer: new HmacSigner('k', 's'),
    serverNow: () => Date.now(),
    recvWindowMs: 5000,
    pingMs: 1000,
    timeoutMs: 1000,
    minBackoffMs: 10,
    maxBackoffMs: 20,
    onEvent: () => {},
    onSubscribed: () => assert.fail('must not subscribe'),
    onDown: () => (downs += 1),
  });
  md.start();
  ud.start();
  await new Promise((r) => setTimeout(r, 300));
  md.stop();
  ud.stop();
  assert.ok(srv.attempts() >= 6, `attempts ${srv.attempts()}`);
  assert.ok(downs >= 3);
  assert.equal(ud.subscribed, false);
  await srv.close();
});
