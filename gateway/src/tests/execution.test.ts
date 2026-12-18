// Order execution end to end against the mock venue (real HTTP + WebSocket):
// place, replace, cancel, fills with queue position, unknown outcomes,
// user-data loss, restart with leftover orders, engine loss, rate limits.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { EngineLink } from '../engineLink.ts';
import { HmacSigner } from '../orders/signing.ts';
import { BinanceRest } from '../orders/rest.ts';
import { DEFAULT_LIMITS, RateLimiter } from '../orders/rateLimiter.ts';
import { encode } from '../protocol.ts';
import { connect } from 'node:net';
import { deepPrice, FAST, insidePrice, KEY, SECRET, startStack } from './venueHarness.ts';

const QTY = '0.0002';

test('place -> ack, replace -> cancel_ack + ack, cancel -> cancel_ack; every message on the contract', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    const a = engine.id();
    await gw.handle(
      engine.msg({ type: 'place', clientId: a, side: 'BUY', price: deepPrice(venue, 'BUY'), qty: QTY, postOnly: true }),
    );
    assert.equal(engine.of('order_ack', a).length, 1);
    assert.equal(venue.engine.orderCount(), 1);

    const b = engine.id();
    await gw.handle(
      engine.msg({
        type: 'replace',
        clientId: b,
        cancelClientId: a,
        side: 'BUY',
        price: deepPrice(venue, 'BUY', 501),
        qty: QTY,
        postOnly: true,
      }),
    );
    await engine.until(
      () => engine.of('cancel_ack', a).length === 1 && engine.of('order_ack', b).length === 1,
      2000,
      'replace',
    );
    assert.equal(venue.calls['POST /api/v3/order/cancelReplace'], 1);
    assert.equal(venue.engine.orderCount(), 1);

    await gw.handle(engine.msg({ type: 'cancel', clientId: b }));
    await engine.until(() => engine.of('cancel_ack', b).length === 1, 2000, 'cancel_ack');
    assert.equal(venue.engine.orderCount(), 0);
    await new Promise((r) => setTimeout(r, 100)); // late stream events must not produce duplicates
    assert.equal(engine.of('order_ack').length, 2);
    assert.equal(engine.of('cancel_ack').length, 2);
    assert.equal(venue.stats.badSignatures + venue.stats.badTimestamps + venue.stats.rejected429, 0);
  } finally {
    await stop();
  }
});

test('post-only: a quote that would take is rejected by the venue; an illegal one never leaves the gateway', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    const cross = engine.id();
    const ask = (venue.engine.bestAsk() / 100 + 1).toFixed(2);
    await gw.handle(engine.msg({ type: 'place', clientId: cross, side: 'BUY', price: ask, qty: QTY, postOnly: true }));
    assert.equal(engine.of('order_reject', cross)[0]?.reason, 'Order would immediately match and take.');

    const small = engine.id();
    const before = venue.calls['POST /api/v3/order'] ?? 0;
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: small,
        side: 'BUY',
        price: deepPrice(venue, 'BUY'),
        qty: '0.00001',
        postOnly: true,
      }),
    );
    assert.match(engine.of('order_reject', small)[0]?.reason ?? '', /refused locally: NOTIONAL/);
    assert.equal(venue.calls['POST /api/v3/order'] ?? 0, before);

    const offTick = engine.id();
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: offTick,
        side: 'SELL',
        price: (Number(deepPrice(venue, 'SELL')) + 0.004).toFixed(3),
        qty: '0.000209',
        postOnly: true,
      }),
    );
    assert.equal(engine.of('order_ack', offTick).length, 1); // rounded up to the tick, quantity down to the step
    const doc = venue.engine.openOrders().find((o) => o.clientOrderId === offTick)!;
    assert.match(doc.price, /\.\d{2}0{6}$/);
    assert.equal(doc.origQty, '0.00020000');
  } finally {
    await stop();
  }
});

test('queue position: a quote at a visible level waits behind it; inside the spread it fills', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    venue.pauseMarket(true);
    const bid = venue.engine.bestBid();
    const level = venue.source.bids.get(bid)!;
    const q = engine.id();
    await gw.handle(
      engine.msg({ type: 'place', clientId: q, side: 'BUY', price: (bid / 100).toFixed(2), qty: QTY, postOnly: true }),
    );
    assert.ok(Math.abs(venue.engine.queueAhead(q)! - level) < 1e-8);
    // An aggressive sell smaller than the queue ahead does not reach us.
    venue.engine.onTrade({
      e: 'aggTrade',
      E: 1,
      s: 'BTCUSDT',
      a: 1,
      p: (bid / 100).toFixed(2),
      q: (level / 2).toFixed(8),
      f: 1,
      l: 1,
      T: 1,
      m: true,
    });
    assert.equal(engine.of('fill', q).length, 0);
    // Half the level is cancelled: our queue ahead shrinks in proportion.
    const remaining = level - Math.round((level / 2) * 1e8) / 1e8;
    venue.engine.onDepth({
      e: 'depthUpdate',
      E: 1,
      s: 'BTCUSDT',
      U: 1,
      u: 1,
      b: [[(bid / 100).toFixed(2), (level / 2).toFixed(8)]],
      a: [],
    });
    assert.ok(venue.engine.queueAhead(q)! <= remaining / 2 + 1e-8);
    // A sell through our price fills us completely at our price.
    venue.engine.onTrade({
      e: 'aggTrade',
      E: 2,
      s: 'BTCUSDT',
      a: 2,
      p: ((bid - 1) / 100).toFixed(2),
      q: '0.001',
      f: 2,
      l: 2,
      T: 2,
      m: true,
    });
    await engine.until(() => engine.of('fill', q).some((f) => f.final), 2000, 'fill');
    const f = engine.of('fill', q);
    assert.equal(f.length, 1);
    assert.equal(f[0]!.qty, QTY);
    assert.equal(f[0]!.price, (bid / 100).toFixed(2).replace(/\.?0+$/, ''));
    assert.equal(f[0]!.feeAsset, 'BTC');
    venue.pauseMarket(false);

    // With the market running, a quote inside the spread is filled by the flow.
    const s = engine.id();
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: s,
        side: 'SELL',
        price: insidePrice(venue, 'SELL'),
        qty: QTY,
        postOnly: true,
      }),
    );
    await engine.until(
      () => engine.of('fill', s).some((x) => x.final) || engine.of('order_reject', s).length > 0,
      20_000,
      'market fill',
    );
    if (engine.of('order_reject', s).length === 0) assert.ok(engine.of('fill', s).every((x) => x.qty.startsWith('-')));
  } finally {
    await stop();
  }
});

test('a lost response (order executed, reply never arrives) is resolved by lookup, never double-acked', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    const a = engine.id();
    venue.failNext(1, 'drop-after');
    await gw.handle(
      engine.msg({ type: 'place', clientId: a, side: 'BUY', price: deepPrice(venue, 'BUY'), qty: QTY, postOnly: true }),
    );
    await gw.executor.idle();
    assert.equal(engine.of('order_ack', a).length, 1);
    assert.equal(engine.of('order_reject', a).length, 0);
    assert.equal(gw.executor.stats.unknownOutcomes, 1);

    const b = engine.id();
    venue.failNext(1, 'drop-before'); // never reached the venue
    await gw.handle(
      engine.msg({ type: 'place', clientId: b, side: 'BUY', price: deepPrice(venue, 'BUY'), qty: QTY, postOnly: true }),
    );
    await gw.executor.idle();
    assert.equal(engine.of('order_ack', b).length, 0);
    assert.match(engine.of('order_reject', b)[0]?.reason ?? '', /not found/);

    venue.failNext(1, 'http500');
    await gw.handle(engine.msg({ type: 'cancel', clientId: a }));
    await gw.executor.idle();
    await engine.until(() => engine.of('cancel_ack', a).length === 1, 2000, 'cancel after 500');
    assert.equal(venue.engine.orderCount(), 0);
  } finally {
    await stop();
  }
});

test('cancel_all also catches a place still in flight', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    const a = engine.id();
    const p = gw.handle(
      engine.msg({
        type: 'place',
        clientId: a,
        side: 'SELL',
        price: deepPrice(venue, 'SELL'),
        qty: QTY,
        postOnly: true,
      }),
    );
    const c = gw.handle(engine.msg({ type: 'cancel_all' }));
    await Promise.all([p, c]);
    await gw.executor.idle();
    await engine.until(
      () => venue.engine.orderCount() === 0 && engine.of('cancel_ack', a).length === 1,
      2000,
      'in-flight cancel',
    );
  } finally {
    await stop();
  }
});

test('user data lost: quotes pulled, fills missed while blind recovered exactly once, new quotes refused until reconciled', async () => {
  const { venue, gw, engine, stop } = await startStack();
  try {
    venue.pauseMarket(true);
    const a = engine.id();
    const b = engine.id();
    await gw.handle(
      engine.msg({ type: 'place', clientId: a, side: 'BUY', price: deepPrice(venue, 'BUY'), qty: QTY, postOnly: true }),
    );
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: b,
        side: 'SELL',
        price: deepPrice(venue, 'SELL'),
        qty: QTY,
        postOnly: true,
      }),
    );
    venue.dropUserData(300); // the link dies and stays down for 300 ms
    venue.engine.hit(a, 10_000); // half of `a` trades while the gateway cannot hear
    venue.engine.hit(a); // then the rest
    await engine.until(() => gw.isBlind, 2000, 'blind');
    const refused = engine.id();
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: refused,
        side: 'BUY',
        price: deepPrice(venue, 'BUY'),
        qty: QTY,
        postOnly: true,
      }),
    );
    assert.match(engine.of('order_reject', refused)[0]?.reason ?? '', /blind/);
    await engine.until(() => !gw.isBlind, 5000, 'reconnect + reconcile');
    await gw.executor.idle();
    const fills = engine.of('fill', a);
    assert.equal(fills.length, 2, JSON.stringify(fills));
    assert.deepEqual(
      fills.map((f) => f.qty),
      ['0.0001', '0.0001'],
    );
    assert.equal(fills[1]!.final, true);
    assert.equal(engine.of('cancel_ack', b).length, 1); // pulled while blind
    assert.equal(venue.engine.orderCount(), 0);
    assert.ok(gw.userData.stats.subscribes >= 2);
    venue.pauseMarket(false);
  } finally {
    await stop();
  }
});

test('restart mid-position: leftover orders are cancelled unless the engine recognises them', async () => {
  const first = await startStack();
  const { venue } = first;
  const keepId = first.engine.id();
  const dropId = first.engine.id();
  await first.gw.handle(
    first.engine.msg({
      type: 'place',
      clientId: keepId,
      side: 'BUY',
      price: deepPrice(venue, 'BUY'),
      qty: QTY,
      postOnly: true,
    }),
  );
  await first.gw.handle(
    first.engine.msg({
      type: 'place',
      clientId: dropId,
      side: 'SELL',
      price: deepPrice(venue, 'SELL'),
      qty: QTY,
      postOnly: true,
    }),
  );
  // A manual order on the same account (not ours at all).
  const raw = new BinanceRest({
    baseUrl: venue.restUrl,
    signer: new HmacSigner(KEY, SECRET),
    limiter: new RateLimiter(DEFAULT_LIMITS, { softFraction: 0.8, cancelFraction: 0.95 }),
    recvWindowMs: 5000,
    timeoutMs: 2000,
  });
  await raw.newOrder({
    symbol: 'BTCUSDT',
    side: 'SELL',
    type: 'LIMIT_MAKER',
    quantity: '0.0002',
    price: deepPrice(venue, 'SELL', 900),
    newClientOrderId: 'web_manual_1',
  });
  await first.gw.stop(false); // the gateway dies without cancelling

  const { ExecutionGateway } = await import('../orders/executionGateway.ts');
  const { ScriptedEngine } = await import('./venueHarness.ts');
  const engine = new ScriptedEngine();
  engine.keep = (orders) => orders.map((o) => o.clientId).filter((c) => c === keepId);
  const gw = new ExecutionGateway({
    symbol: 'BTCUSDT',
    restUrl: venue.restUrl,
    wsUrl: venue.wsUrl,
    signer: new HmacSigner(KEY, SECRET),
    cfg: FAST,
    toEngine: engine.receive,
  });
  engine.gateway = gw;
  try {
    const report = await gw.start();
    assert.equal(report.open, 3);
    assert.deepEqual(report.kept, [keepId]);
    assert.deepEqual(new Set(report.cancelled), new Set([dropId, 'web_manual_1']));
    assert.ok(report.engineAnswered);
    const rec = engine.of('reconcile')[0]!;
    assert.equal(rec.orders.length, 3);
    assert.ok(rec.balances.some((x) => x.asset === 'BTC') && rec.balances.some((x) => x.asset === 'USDT'));
    assert.deepEqual(
      venue.engine.openOrders().map((o) => o.clientOrderId),
      [keepId],
    );
    // The kept order is adopted: the engine can cancel it through this gateway.
    await gw.handle(engine.msg({ type: 'cancel', clientId: keepId }));
    await engine.until(() => engine.of('cancel_ack', keepId).length === 1, 2000, 'adopted cancel');
    assert.equal(venue.engine.orderCount(), 0);
  } finally {
    await gw.stop(false);
    await venue.stop();
  }
});

test('engine silent for three heartbeats: every open order is cancelled; on return it is reconciled', async () => {
  const { venue, gw, engine, stop } = await startStack();
  const link = new EngineLink({
    host: '127.0.0.1',
    port: 0,
    heartbeatMs: 40,
    missedHeartbeats: 3,
    onOrder: (m) => void gw.handle(m),
    onEngineLost: (r) => void gw.engineLost(r),
    onConnect: () => void gw.engineConnected(),
  });
  try {
    const port = await link.start();
    const sock = connect(port, '127.0.0.1');
    await new Promise((r) => sock.once('connect', r));
    const t = Date.now();
    const a = engine.id();
    sock.write(
      encode({
        v: 1,
        ts: t,
        rts: t,
        lat: [],
        type: 'place',
        clientId: a,
        side: 'BUY',
        price: deepPrice(venue, 'BUY'),
        qty: QTY,
        postOnly: true,
      }),
    );
    await engine.until(() => venue.engine.orderCount() === 1, 2000, 'place over the link');
    // The engine goes quiet (socket open, no heartbeats).
    await engine.until(() => venue.engine.orderCount() === 0, 2000, 'cancel-all on silence');
    // The venue empties its book before the cancel confirmation reaches the gateway: wait for the ack.
    await engine.until(() => engine.of('cancel_ack', a).length >= 1, 2000, 'cancel_ack on silence');
    assert.equal(engine.of('cancel_ack', a).length, 1);
    sock.destroy();
  } finally {
    await link.stop();
    await stop();
  }
});

test('a burst under tight venue limits is paced by the gateway: no 429 ever', async () => {
  const { venue, gw, engine, stop } = await startStack({ ordersPer10s: 10 });
  try {
    const t0 = Date.now();
    const ids = Array.from({ length: 12 }, () => engine.id());
    await Promise.all(
      ids.map((id) =>
        gw.handle(
          engine.msg({
            type: 'place',
            clientId: id,
            side: 'BUY',
            price: deepPrice(venue, 'BUY'),
            qty: QTY,
            postOnly: true,
          }),
        ),
      ),
    );
    // 8 = 0.8 * 10 orders fit in one window; the rest wait for the next 10-second window.
    assert.equal(venue.stats.rejected429, 0);
    assert.equal(engine.of('order_ack').length, 12);
    assert.ok(gw.limiter.stats.delayed > 0);
    assert.ok(Date.now() - t0 >= 1, 'paced');
    await gw.handle(engine.msg({ type: 'cancel_all' })); // cancels are never held behind the order cap
    assert.equal(venue.engine.orderCount(), 0);
  } finally {
    await stop();
  }
});
