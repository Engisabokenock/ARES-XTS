// Order round trips through the full execution gateway, on Binance testnet or the mock venue.
//
//   npx tsx src/tools/roundTrips.ts --venue mock    --n 1000 --disconnect-at 500
//   npx tsx src/tools/roundTrips.ts --venue testnet --n 1000 --disconnect-at 500
//      (testnet keys from BINANCE_TESTNET_API_KEY + BINANCE_TESTNET_API_SECRET, or
//       BINANCE_TESTNET_PRIVATE_KEY_PEM / _PRIVATE_KEY_FILE for an Ed25519 key)
//
// One round trip: place a post-only quote a few ticks behind the touch -> ack;
// replace it one tick further (cancel-replace) -> cancel_ack + ack; cancel -> cancel_ack.
// Every --fill-every round trips: a market buy and a market sell of the minimum size
// (fills through the same path the engine's unwind uses).
// At --disconnect-at: the forced-disconnect drill. Two quotes rest; the user-data
// link is cut; while the gateway is blind one quote is cancelled behind its back
// (and, on the mock venue, the other is filled) and an orphan order is placed on
// the account directly; the gateway must pull its quotes, reconnect, reconcile,
// deliver every missed outcome exactly once and leave nothing open.
//
// Done when: every order closed, nothing open on the exchange, every message on
// the contract, every engine order answered exactly once. Mainnet is refused.
// A JSON report is written to data/reports/gateway/.

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import { argValue, loadBaseConfig } from '../config.ts';
import type { EngineOrder } from '../engineLink.ts';
import { MockVenue } from '../mock/venueServer.ts';
import { add, dec, fmt, mul, roundToStep, sub } from '../orders/decimal.ts';
import { ExecutionGateway } from '../orders/executionGateway.ts';
import { HmacSigner, signerFromEnv, type Signer } from '../orders/signing.ts';
import { WS_API } from '../orders/userDataStream.ts';
import { VENUES } from '../binance/client.ts';
import { validateMessage, type WireMessage } from '../protocol.ts';

interface Args {
  venue: 'mock' | 'testnet';
  n: number;
  disconnectAt: number; // 0 disables
  fillEvery: number; // 0 disables
  lanes: number;
  symbol: string;
  out: string;
}

function parse(argv: string[]): Args {
  const venue = argValue(argv, 'venue') ?? 'mock';
  if (venue === 'mainnet') throw new Error('round trips run on testnet or the mock venue only, never mainnet');
  if (venue !== 'mock' && venue !== 'testnet') throw new Error(`unknown venue ${venue}`);
  const num = (k: string, d: number): number => {
    const v = argValue(argv, k);
    const x = v === undefined ? d : Number(v);
    if (!Number.isInteger(x) || x < 0) throw new Error(`--${k} must be a non-negative integer`);
    return x;
  };
  return {
    venue,
    n: num('n', 1000),
    disconnectAt: num('disconnect-at', 500),
    fillEvery: num('fill-every', 50),
    lanes: Math.max(1, num('lanes', 4)),
    symbol: (argValue(argv, 'symbol') ?? loadBaseConfig().symbol).toUpperCase(),
    out:
      argValue(argv, 'out') ??
      new URL('../../../data/reports/gateway/', import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, '$1'),
  };
}

// The engine side for this script: sends orders, records and checks every answer.
class Engine {
  readonly got: WireMessage[] = [];
  readonly invalid: string[] = [];
  readonly live = new Set<string>();
  gw: ExecutionGateway | null = null;
  private seq = 0;

  receive = (m: WireMessage): boolean => {
    const err = validateMessage(m);
    if (err) this.invalid.push(`${err}: ${JSON.stringify(m)}`);
    this.got.push(m);
    if (m.type === 'order_ack' && (m.status === 'NEW' || m.status === 'PARTIALLY_FILLED')) this.live.add(m.clientId);
    if (m.type === 'cancel_ack' || m.type === 'order_reject' || (m.type === 'fill' && m.final))
      this.live.delete(m.clientId);
    if (m.type === 'reconcile') {
      const keep = m.orders.map((o) => o.clientId).filter((c) => this.live.has(c));
      queueMicrotask(() => void this.gw?.handle(this.msg({ type: 'reconcile_ack', keep })));
    }
    return true;
  };

  msg(body: Record<string, unknown>): EngineOrder {
    const t = Date.now();
    const m = { v: 1, ts: t, rts: t, lat: [], ...body } as unknown as EngineOrder;
    const err = validateMessage(m);
    if (err) throw new Error(`engine built an invalid message: ${err}`);
    return m;
  }

  id(p = 'rt'): string {
    return `${p}-${Date.now().toString(36)}-${(++this.seq).toString(36)}`;
  }

  count(type: WireMessage['type'], clientId: string): number {
    return this.got.filter((m) => m.type === type && 'clientId' in m && m.clientId === clientId).length;
  }

  answered(clientId: string): boolean {
    return this.count('order_ack', clientId) + this.count('order_reject', clientId) > 0;
  }

  closed(clientId: string): boolean {
    return (
      this.count('order_reject', clientId) > 0 ||
      this.count('cancel_ack', clientId) > 0 ||
      this.got.some((m) => m.type === 'fill' && m.clientId === clientId && m.final)
    );
  }

  async until(pred: () => boolean, ms: number, what: string): Promise<void> {
    const end = Date.now() + ms;
    while (!pred()) {
      if (Date.now() > end) throw new Error(`timed out after ${ms} ms waiting for ${what}`);
      await new Promise((r) => setTimeout(r, 2));
    }
  }
}

async function main(): Promise<void> {
  const a = parse(process.argv.slice(2));
  const base = loadBaseConfig();
  const cfg = base.gateway;
  let venue: MockVenue | null = null;
  let restUrl: string;
  let wsUrl: string;
  let signer: Signer;
  if (a.venue === 'mock') {
    venue = new MockVenue({ apiKey: 'mock-key', apiSecret: 'mock-secret', symbol: a.symbol, stepMs: 20 });
    ({ restUrl, wsUrl } = await venue.start());
    signer = new HmacSigner('mock-key', 'mock-secret');
  } else {
    restUrl = VENUES.testnet.rest;
    wsUrl = WS_API.testnet;
    signer = signerFromEnv('BINANCE_TESTNET', process.env, (p) => readFileSync(p, 'utf8'));
  }

  const engine = new Engine();
  const log = (m: string): void => console.log(`[gateway] ${m}`);
  const gw = new ExecutionGateway({ symbol: a.symbol, restUrl, wsUrl, signer, cfg, toEngine: engine.receive, log });
  engine.gw = gw;
  const t0 = Date.now();
  const startReport = await gw.start();
  console.log(
    `started on ${a.venue}: ${startReport.open} open orders found, ${startReport.cancelled.length} cancelled`,
  );

  const r = gw.rules;
  const tick = r.tickSize;
  const quotes: string[] = [];
  const markets: string[] = [];
  const failures: string[] = [];
  let book = await gw.rest.bookTicker(a.symbol);
  let bookAt = Date.now();
  const touch = async (): Promise<{ bid: string; ask: string }> => {
    if (Date.now() - bookAt > 2_000) {
      book = await gw.rest.bookTicker(a.symbol);
      bookAt = Date.now();
    }
    return { bid: book.bidPrice, ask: book.askPrice };
  };
  // Minimum legal size at this price: max(minQty, minNotional / price) rounded up to the step, plus one step.
  const minQty = (price: string): string => {
    const need = Math.max(Number(fmt(r.minQty)), (Number(fmt(r.minNotional)) * 1.2) / Number(price));
    return fmt(roundToStep(dec(need.toFixed(8)), r.stepSize, 'up'));
  };
  // A price `ticks` ticks behind `px` (lower for a BUY, higher for a SELL), exact.
  const away = (px: string, ticks: number, side: 'BUY' | 'SELL'): string => {
    const d = mul(tick, dec(String(ticks)));
    return fmt(side === 'BUY' ? sub(dec(px), d) : add(dec(px), d));
  };
  const WAIT = 15_000;

  async function roundTrip(i: number): Promise<void> {
    const side: 'BUY' | 'SELL' = i % 2 === 0 ? 'BUY' : 'SELL';
    const { bid, ask } = await touch();
    const ref = side === 'BUY' ? bid : ask;
    const price = away(ref, 20 + (i % 10), side);
    const qty = minQty(ref);
    const q1 = engine.id();
    quotes.push(q1);
    await gw.handle(engine.msg({ type: 'place', clientId: q1, side, price, qty, postOnly: true }));
    await engine.until(() => engine.answered(q1), WAIT, `ack ${q1}`);
    if (engine.count('order_reject', q1)) {
      failures.push(
        `round trip ${i}: place rejected: ${JSON.stringify(engine.got.find((m) => m.type === 'order_reject' && m.clientId === q1))}`,
      );
      return;
    }
    const q2 = engine.id();
    quotes.push(q2);
    await gw.handle(
      engine.msg({
        type: 'replace',
        clientId: q2,
        cancelClientId: q1,
        side,
        price: away(price, 1, side),
        qty,
        postOnly: true,
      }),
    );
    await engine.until(() => engine.answered(q2) && engine.closed(q1), WAIT, `replace ${q1} -> ${q2}`);
    if (!engine.count('order_ack', q2)) return; // replaced away (e.g. q1 filled meanwhile): q2 already answered
    await gw.handle(engine.msg({ type: 'cancel', clientId: q2 }));
    await engine.until(() => engine.closed(q2), WAIT, `cancel ${q2}`);
  }

  async function fills(i: number): Promise<void> {
    const { ask } = await touch();
    const qty = minQty(ask);
    for (const side of ['BUY', 'SELL'] as const) {
      const m = engine.id('u');
      markets.push(m);
      await gw.handle(engine.msg({ type: 'market', clientId: m, side, qty }));
      await engine.until(() => engine.closed(m), WAIT, `market ${m}`);
      if (!engine.got.some((x) => x.type === 'fill' && x.clientId === m))
        failures.push(`round trip ${i}: market ${side} got no fill`);
    }
  }

  const drill: Record<string, unknown> = {};
  async function disconnectDrill(): Promise<void> {
    const { bid, ask } = await touch();
    const qa = engine.id('d');
    const qb = engine.id('d');
    quotes.push(qa, qb);
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: qa,
        side: 'BUY',
        price: away(bid, 30, 'BUY'),
        qty: minQty(bid),
        postOnly: true,
      }),
    );
    await gw.handle(
      engine.msg({
        type: 'place',
        clientId: qb,
        side: 'SELL',
        price: away(ask, 30, 'SELL'),
        qty: minQty(ask),
        postOnly: true,
      }),
    );
    await engine.until(() => engine.count('order_ack', qa) + engine.count('order_ack', qb) === 2, WAIT, 'drill quotes');
    const orphan = `orphan-${Date.now().toString(36)}`;
    const subscribesBefore = gw.userData.stats.subscribes;
    if (venue)
      venue.dropUserData(1_500); // the network fails and stays down for 1.5 s
    else gw.userData.forceDisconnect('drill: forced disconnect');
    // Behind the gateway's back while it is blind:
    if (venue) venue.engine.hit(qa); // the market fills one quote
    await gw.rest.cancelOrder({ symbol: a.symbol, origClientOrderId: venue ? qb : qa }); // someone cancels another
    await gw.rest.newOrder({
      symbol: a.symbol,
      side: 'SELL',
      type: 'LIMIT_MAKER',
      quantity: minQty(ask),
      price: away(ask, 40, 'SELL'),
      newClientOrderId: orphan,
    });
    await engine.until(
      () => gw.userData.stats.subscribes > subscribesBefore && !gw.isBlind,
      60_000,
      'user data back and reconciled',
    );
    await gw.executor.idle();
    const open = await gw.rest.openOrders(a.symbol);
    drill.blindEvents = gw.events.filter((e) => /blind|reconcil/.test(e)).slice(-6);
    drill.filledWhileBlind = venue ? engine.got.filter((m) => m.type === 'fill' && m.clientId === qa).length : null;
    drill.cancelAcks = { [qa]: engine.count('cancel_ack', qa), [qb]: engine.count('cancel_ack', qb) };
    drill.orphanStillOpen = open.some((o) => o.clientOrderId === orphan);
    drill.openAfter = open.length;
    if (venue && drill.filledWhileBlind !== 1)
      failures.push(`drill: fill missed while blind delivered ${String(drill.filledWhileBlind)} times`);
    const cancelled = venue ? qb : qa;
    if (engine.count('cancel_ack', cancelled) !== 1)
      failures.push(`drill: external cancel of ${cancelled} acked ${engine.count('cancel_ack', cancelled)} times`);
    if (!venue && engine.count('cancel_ack', qb) !== 1) failures.push(`drill: ${qb} not pulled while blind`);
    if (drill.orphanStillOpen) failures.push('drill: orphan order still open after reconciliation');
    if (open.length) failures.push(`drill: ${open.length} orders open after reconciliation`);
  }

  // Lanes run round trips concurrently; the drill runs alone.
  let next = 0;
  let done = 0;
  let drillDone = !a.disconnectAt || a.disconnectAt >= a.n;
  async function lane(): Promise<void> {
    for (;;) {
      const i = next++;
      if (i >= a.n) return;
      if (!drillDone && i === a.disconnectAt) {
        while (done < i) await new Promise((res) => setTimeout(res, 10)); // the drill runs alone
        try {
          await disconnectDrill();
        } catch (e) {
          failures.push(`drill: ${String(e)}`);
        }
        drillDone = true;
      } else if (i > a.disconnectAt) {
        while (!drillDone) await new Promise((res) => setTimeout(res, 10));
      }
      try {
        await roundTrip(i);
        if (a.fillEvery && i % a.fillEvery === a.fillEvery - 1) await fills(i);
      } catch (e) {
        failures.push(`round trip ${i}: ${String(e)}`);
      }
      done++;
      if (done % 100 === 0)
        console.log(
          `${done}/${a.n} round trips, ${failures.length} failures, ${((Date.now() - t0) / 1000).toFixed(0)} s`,
        );
    }
  }
  await Promise.all(Array.from({ length: a.lanes }, () => lane()));
  await gw.executor.idle();

  // Verification: nothing open, every order closed, every order answered exactly once.
  const open = await gw.rest.openOrders(a.symbol);
  const orphans = open.map((o) => o.clientOrderId);
  const all = [...quotes, ...markets];
  const doubleAck = all.filter((c) => engine.count('order_ack', c) > 1);
  const doubleClose = all.filter(
    (c) =>
      engine.count('cancel_ack', c) > 1 ||
      engine.got.filter((m) => m.type === 'fill' && m.clientId === c && m.final).length > 1,
  );
  const unanswered = all.filter((c) => !engine.answered(c));
  const unclosed = all.filter((c) => !engine.closed(c));
  const liveInTracker = gw.tracker.live().map((o) => o.clientId);
  // Fills sum to what the exchange executed (market orders checked one by one).
  const fillMismatch: string[] = [];
  for (const m of markets) {
    const got = engine.got
      .filter((x) => x.type === 'fill' && x.clientId === m)
      .reduce((s, x) => s + Math.abs(Number((x as { qty: string }).qty)), 0);
    try {
      const doc = await gw.rest.getOrder(a.symbol, m);
      if (Math.abs(got - Number(doc.executedQty)) > 1e-12)
        fillMismatch.push(`${m}: fills ${got} vs executed ${doc.executedQty}`);
    } catch (e) {
      if (got > 0) fillMismatch.push(`${m}: fills ${got} but lookup failed: ${String(e)}`);
    }
  }
  await gw.stop(true);
  if (venue) await venue.stop();

  const report = {
    venue: a.venue,
    symbol: a.symbol,
    roundTrips: a.n,
    seconds: (Date.now() - t0) / 1000,
    orders: { quotes: quotes.length, markets: markets.length },
    messages: Object.fromEntries(
      ['order_ack', 'order_reject', 'cancel_ack', 'fill', 'reconcile'].map((t) => [
        t,
        engine.got.filter((m) => m.type === t).length,
      ]),
    ),
    invalidMessages: engine.invalid.length,
    orphans,
    liveInTracker,
    unanswered,
    unclosed,
    doubleAck,
    doubleClose,
    fillMismatch,
    drill,
    limiter: gw.limiter.stats,
    usage: gw.limiter.usage(),
    executor: gw.executor.stats,
    tracker: gw.tracker.stats,
    userData: gw.userData.stats,
    venueStats: venue ? { ...venue.stats, matching: venue.engine.stats } : undefined,
    failures,
  };
  const ok =
    failures.length === 0 &&
    orphans.length === 0 &&
    liveInTracker.length === 0 &&
    unanswered.length === 0 &&
    unclosed.length === 0 &&
    doubleAck.length === 0 &&
    doubleClose.length === 0 &&
    fillMismatch.length === 0 &&
    engine.invalid.length === 0 &&
    (!venue || venue.stats.rejected429 === 0);
  mkdirSync(a.out, { recursive: true });
  const file = join(a.out, `roundtrips_${a.venue}_${new Date().toISOString().replace(/[:.]/g, '-')}.json`);
  writeFileSync(file, JSON.stringify({ ok, ...report }, null, 2) + '\n');
  console.log(
    JSON.stringify(
      {
        ok,
        seconds: report.seconds,
        orders: report.orders,
        messages: report.messages,
        orphans: orphans.length,
        failures: failures.slice(0, 5),
        drill,
      },
      null,
      2,
    ),
  );
  console.log(`report: ${file}`);
  process.exitCode = ok ? 0 : 1;
}

main().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
