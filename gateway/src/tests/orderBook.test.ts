import assert from 'node:assert/strict';
import { test } from 'node:test';

import { BookSync, L2Book } from '../market-data/orderBook.ts';
import type { DepthUpdate } from '../types.ts';

const ev = (U: number, u: number, b: [string, string][] = [], a: [string, string][] = []): DepthUpdate => ({
  e: 'depthUpdate',
  E: 0,
  s: 'BTCUSDT',
  U,
  u,
  b,
  a,
});

const snap = (lastUpdateId: number) => ({
  lastUpdateId,
  bids: [
    ['100.00', '1.0'],
    ['99.00', '2.0'],
  ] as [string, string][],
  asks: [
    ['101.00', '1.5'],
    ['102.00', '3.0'],
  ] as [string, string][],
});

test('documented sync: drop events covered by the snapshot, apply the rest', () => {
  const s = new BookSync();
  assert.deepEqual(s.onDepth(ev(95, 99)), { kind: 'buffered', first: true });
  assert.deepEqual(s.onDepth(ev(100, 104, [['100.00', '5.0']])), { kind: 'buffered', first: false });
  assert.deepEqual(s.onDepth(ev(105, 106, [], [['101.00', '0']])), { kind: 'buffered', first: false });
  const r = s.onSnapshot(snap(102));
  assert.equal(r.kind, 'synced');
  // 95..99 dropped (u <= 102); 100..104 straddles 103 and is applied; 105..106 applied.
  assert.deepEqual(r, { kind: 'synced', lastUpdateId: 106, applied: 2 });
  assert.equal(s.book.bids.get('100.00'), '5.0');
  assert.equal(s.book.asks.has('101.00'), false); // qty 0 removes the level
  assert.equal(s.book.bestAsk(), 102);
});

test('snapshot older than the first buffered event is rejected', () => {
  const s = new BookSync();
  s.onDepth(ev(200, 205));
  assert.deepEqual(s.onSnapshot(snap(150)), { kind: 'too_old', lastUpdateId: 150, firstU: 200 });
  assert.equal(s.state, 'buffering');
  assert.equal(s.onSnapshot(snap(203)).kind, 'synced');
});

test('gap after sync resets the book and buffers the event', () => {
  const s = new BookSync();
  s.onDepth(ev(10, 12));
  s.onSnapshot(snap(11));
  assert.equal(s.lastUpdateId, 12);
  assert.deepEqual(s.onDepth(ev(10, 12)), { kind: 'stale' });
  assert.deepEqual(s.onDepth(ev(13, 15)), { kind: 'applied' });
  assert.deepEqual(s.onDepth(ev(18, 20)), { kind: 'gap', expected: 16, got: 18 });
  assert.equal(s.state, 'buffering');
  assert.equal(s.book.bids.size, 0);
  assert.equal(s.onSnapshot(snap(19)).kind, 'synced');
  assert.equal(s.lastUpdateId, 20);
});

test('book snapshot round-trip and crossed detection', () => {
  const b = new L2Book();
  b.load(snap(1));
  const out = b.toSnapshot(7);
  assert.deepEqual(
    out.bids.map((l) => l[0]),
    ['100.00', '99.00'],
  );
  assert.deepEqual(
    out.asks.map((l) => l[0]),
    ['101.00', '102.00'],
  );
  assert.equal(b.crossed(), false);
  b.bids.set('101.00', '1');
  assert.equal(b.crossed(), true);
});
