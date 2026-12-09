import assert from 'node:assert/strict';
import { test } from 'node:test';

import { HISTORY_ORDERS, HISTORY_TRADES, MatchingEngine, VenueError } from '../mock/matching.ts';

const engine = (history?: number): MatchingEngine =>
  new MatchingEngine({
    history,
    symbol: 'BTCUSDT',
    base: 'BTC',
    quote: 'USDT',
    book: { bids: new Map([[6_700_000, 1]]), asks: new Map([[6_700_010, 1]]) },
    balances: { BTC: 10, USDT: 1_000_000 },
    makerFee: 0,
    takerFee: 0.001,
    now: () => 1_793_600_000_000,
  });

const quote = (m: MatchingEngine, cid: string): number =>
  m.place({
    symbol: 'BTCUSDT',
    side: 'BUY',
    type: 'LIMIT_MAKER',
    price: '66999.00',
    quantity: '0.0001',
    newClientOrderId: cid,
  }).orderId;

test('order and trade history stay bounded and keep open and recent orders', () => {
  const m = engine();
  const open = quote(m, 'q-open'); // rests through the whole run
  const n = Math.max(HISTORY_ORDERS, HISTORY_TRADES) + 2_000;
  const ids: number[] = [];
  for (let i = 0; i < n; i++) {
    ids.push(quote(m, `q-${i}`));
    m.hit(`q-${i}`); // filled in full: closed, one trade
  }
  const first = ids[0];
  const last = ids[ids.length - 1];
  assert.equal(m.getOrder({ orderId: open }).status, 'NEW');
  assert.equal(m.getOrder({ origClientOrderId: 'q-open' }).orderId, open);
  assert.equal(m.getOrder({ orderId: last }).status, 'FILLED');
  assert.equal(m.myTrades(last).length, 1);
  assert.throws(
    () => m.getOrder({ orderId: first }),
    (e: unknown) => e instanceof VenueError && e.code === -2013,
  );
  assert.deepEqual(m.myTrades(first), []);
  assert.equal(m.orderCount(), 1);
  assert.equal(m.stats.fills, n);
});

test('a smaller history cap is honoured (soak tests reach it in minutes)', () => {
  const m = engine(100);
  const ids: number[] = [];
  for (let i = 0; i < 250; i++) {
    ids.push(quote(m, `q-${i}`));
    m.hit(`q-${i}`);
  }
  assert.equal(m.getOrder({ orderId: ids[ids.length - 1] }).status, 'FILLED');
  assert.throws(() => m.getOrder({ orderId: ids[100] }), VenueError);
  assert.deepEqual(m.myTrades(ids[100]), []);
  assert.equal(m.myTrades(ids[ids.length - 1]).length, 1);
});
