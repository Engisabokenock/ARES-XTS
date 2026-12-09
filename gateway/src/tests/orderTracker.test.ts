// The order tracker tells the engine each fact once, whatever order the sources arrive in.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { OrderTracker, type ExecutionReport } from '../orders/orderTracker.ts';
import { validateMessage, type WireMessage } from '../protocol.ts';

function setup() {
  const out: WireMessage[] = [];
  const t = new OrderTracker({
    symbol: 'BTCUSDT',
    quoteAsset: 'USDT',
    emit: (m) => {
      assert.equal(validateMessage(m), null, JSON.stringify(m));
      out.push(m);
    },
    now: () => 1_793_600_000_000,
  });
  return { t, out, types: () => out.map((m) => m.type) };
}

const er = (o: Partial<ExecutionReport>): ExecutionReport => ({
  e: 'executionReport',
  E: 1,
  s: 'BTCUSDT',
  c: 'q-1',
  C: '',
  S: 'BUY',
  o: 'LIMIT_MAKER',
  q: '0.00020000',
  p: '67000.00000000',
  x: 'NEW',
  X: 'NEW',
  r: 'NONE',
  i: 11,
  l: '0.00000000',
  z: '0.00000000',
  L: '0.00000000',
  n: '0',
  N: null,
  T: 1,
  t: -1,
  ...o,
});

test('ack once, fills once by trade id, final on FILLED', () => {
  const { t, out, types } = setup();
  t.register('q-1', 'quote', 'BUY', '67000.00', '0.0002');
  t.applyExecutionReport(er({}));
  t.ack('q-1', 11, 'NEW'); // the REST response arriving after the stream
  t.applyExecutionReport(
    er({ x: 'TRADE', X: 'PARTIALLY_FILLED', l: '0.00010000', L: '67000.00', n: '0.0000001', N: 'BTC', t: 500 }),
  );
  t.applyExecutionReport(
    er({ x: 'TRADE', X: 'PARTIALLY_FILLED', l: '0.00010000', L: '67000.00', n: '0.0000001', N: 'BTC', t: 500 }),
  ); // duplicate
  t.applyTrades(
    'q-1',
    [
      {
        id: 500,
        orderId: 11,
        price: '67000.00',
        qty: '0.0001',
        commission: '0.0000001',
        commissionAsset: 'BTC',
        time: 1,
        isBuyer: true,
        isMaker: true,
      },
      {
        id: 501,
        orderId: 11,
        price: '67000.00',
        qty: '0.0001',
        commission: '0.0000001',
        commissionAsset: 'BTC',
        time: 2,
        isBuyer: true,
        isMaker: true,
      },
    ],
    'FILLED',
  );
  t.applyExecutionReport(
    er({ x: 'TRADE', X: 'FILLED', l: '0.00010000', L: '67000.00', n: '0.0000001', N: 'BTC', t: 501 }),
  ); // late duplicate
  assert.deepEqual(types(), ['order_ack', 'fill', 'fill']);
  const fills = out.filter((m) => m.type === 'fill') as Extract<WireMessage, { type: 'fill' }>[];
  assert.deepEqual(
    fills.map((f) => [f.qty, f.final]),
    [
      ['0.0001', false],
      ['0.0001', true],
    ],
  );
  assert.equal(t.stats.duplicateFills, 3); // stream repeat, myTrades repeat, late stream event
  assert.equal(t.get('q-1')!.status, 'filled');
});

test('a fill that arrives before the ack is preceded by the ack; sells are negative', () => {
  const { t, out, types } = setup();
  t.register('q-2', 'quote', 'SELL', '67001.00', '0.0001');
  t.applyExecutionReport(
    er({
      c: 'q-2',
      S: 'SELL',
      i: 12,
      x: 'TRADE',
      X: 'FILLED',
      l: '0.0001',
      L: '67001.00',
      n: '0.0067',
      N: 'USDT',
      t: 9,
    }),
  );
  assert.deepEqual(types(), ['order_ack', 'fill']);
  const f = out[1] as Extract<WireMessage, { type: 'fill' }>;
  assert.equal(f.qty, '-0.0001');
  assert.equal(f.final, true);
});

test('a cancel event names the original order in C; cancel_ack once', () => {
  const { t, types } = setup();
  t.register('q-3', 'quote', 'BUY', '67000.00', '0.0001');
  t.ack('q-3', 13, 'NEW');
  t.applyExecutionReport(er({ c: 'web_cancel_xyz', C: 'q-3', i: 13, x: 'CANCELED', X: 'CANCELED' }));
  t.canceled('q-3', 'canceled'); // REST response after the stream
  assert.deepEqual(types(), ['order_ack', 'cancel_ack']);
  assert.ok(t.isTerminal(t.get('q-3')!));
});

test('a reject is sent only for an order that never rested', () => {
  const { t, types } = setup();
  t.register('q-4', 'quote', 'BUY', '67000.00', '0.0001');
  t.reject('q-4', 'Order would immediately match and take.');
  t.reject('q-4', 'again');
  t.register('q-5', 'quote', 'BUY', '67000.00', '0.0001');
  t.ack('q-5', 15, 'NEW');
  t.reject('q-5', 'too late');
  assert.deepEqual(types(), ['order_reject', 'order_ack']);
  assert.throws(() => t.register('q-5', 'quote', 'BUY', '1', '1'), /already used/);
});

test('events for orders this gateway did not place, or another symbol, are not forwarded', () => {
  const { t, out } = setup();
  assert.equal(t.applyExecutionReport(er({ c: 'manual', i: 99 })), false);
  assert.equal(t.applyExecutionReport(er({ s: 'ETHUSDT' })), false);
  assert.equal(out.length, 0);
  assert.equal(t.stats.foreignEvents, 1);
});

test('an expired market order: fills, then cancel_ack with the reason', () => {
  const { t, out, types } = setup();
  t.register('u-1', 'market', 'SELL', '0', '0.001');
  t.applyOrder(
    {
      symbol: 'BTCUSDT',
      orderId: 20,
      clientOrderId: 'u-1',
      price: '0',
      origQty: '0.001',
      executedQty: '0.0004',
      status: 'EXPIRED',
      type: 'MARKET',
      side: 'SELL',
      fills: [{ price: '66999.00', qty: '0.0004', commission: '0.0268', commissionAsset: 'USDT', tradeId: 70 }],
    },
    'u-1',
  );
  assert.deepEqual(types(), ['order_ack', 'fill', 'cancel_ack']);
  assert.equal((out[2] as { reason: string }).reason, 'expired: EXPIRED');
});
