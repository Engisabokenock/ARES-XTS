// The rate limiter slows down before the limits, never after.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { DEFAULT_LIMITS, parseRateLimits, RateLimiter, type RateLimitSpec } from '../orders/rateLimiter.ts';

const ORDER = { weight: 1, orders: 1 };
const CANCEL = { weight: 1, orders: 0 };

function limiter(t: { now: number }, limits: RateLimitSpec[] = [{ kind: 'ORDERS', intervalMs: 10_000, limit: 10 }]) {
  return new RateLimiter(limits, {
    softFraction: 0.8,
    cancelFraction: 0.95,
    now: () => t.now,
    sleep: async (ms) => {
      t.now += ms;
    },
  });
}

test('exchangeInfo limits are parsed into windows', () => {
  const l = parseRateLimits([
    { rateLimitType: 'REQUEST_WEIGHT', interval: 'MINUTE', intervalNum: 1, limit: 6000 },
    { rateLimitType: 'ORDERS', interval: 'SECOND', intervalNum: 10, limit: 100 },
    { rateLimitType: 'ORDERS', interval: 'DAY', intervalNum: 1, limit: 200000 },
    { rateLimitType: 'RAW_REQUESTS', interval: 'MINUTE', intervalNum: 5, limit: 61000 },
    { rateLimitType: 'CONNECTIONS', interval: 'MINUTE', intervalNum: 5, limit: 300 },
  ]);
  assert.deepEqual(l, DEFAULT_LIMITS);
});

test('new orders stop at the soft fraction; cancels keep their headroom', async () => {
  const t = { now: 1_000_000 };
  const rl = limiter(t);
  for (let i = 0; i < 8; i++) (await rl.acquire(ORDER, 'order')).done();
  assert.equal(rl.delayFor(ORDER, 'order'), 10_000); // 9th order would pass 0.8 * 10: wait for the window
  assert.equal(rl.delayFor(CANCEL, 'cancel'), 0); // cancels do not count orders
  const tight = limiter(t, [{ kind: 'REQUEST_WEIGHT', intervalMs: 60_000, limit: 20 }]);
  for (let i = 0; i < 16; i++) (await tight.acquire(CANCEL, 'order')).done();
  assert.ok(tight.delayFor(ORDER, 'order') > 0); // 17 > 16 = 0.8 * 20
  assert.equal(tight.delayFor(CANCEL, 'cancel'), 0); // 17 <= 19 = 0.95 * 20
  for (let i = 0; i < 3; i++) (await tight.acquire(CANCEL, 'cancel')).done();
  assert.ok(tight.delayFor(CANCEL, 'cancel') > 0); // even cancels stop below the hard limit
});

test('header counts are authoritative and the window rolls', async () => {
  const t = { now: 1_000_000 };
  const rl = limiter(t);
  const tk = await rl.acquire(ORDER, 'order');
  tk.done({ 'x-mbx-order-count-10s': '8', 'X-MBX-ORDER-COUNT-1D': '500', 'x-mbx-used-weight-1m': '3' });
  assert.equal(rl.usage()[0]!.used, 8); // other gateways on the same account count too
  assert.ok(rl.delayFor(ORDER, 'order') > 0);
  t.now = 1_010_000; // next 10 s window
  assert.equal(rl.delayFor(ORDER, 'order'), 0);
  assert.equal(rl.usage()[0]!.used, 0);
});

test('a header from a request sent in the previous window is ignored', async () => {
  const t = { now: 1_009_990 };
  const rl = limiter(t);
  const tk = await rl.acquire(ORDER, 'order');
  t.now = 1_010_005;
  tk.done({ 'x-mbx-order-count-10s': '9' });
  assert.equal(rl.usage()[0]!.used, 0);
});

test('in-flight requests count before their responses arrive', async () => {
  const t = { now: 1_000_000 };
  const rl = limiter(t);
  const open = [];
  for (let i = 0; i < 8; i++) open.push(await rl.acquire(ORDER, 'order'));
  assert.ok(rl.delayFor(ORDER, 'order') > 0);
  for (const x of open) x.done();
  assert.equal(rl.usage()[0]!.inflight, 0);
  assert.equal(rl.usage()[0]!.used, 8);
});

test('under a burst the limiter waits and never exceeds the cap', async () => {
  const t = { now: 1_000_000 };
  const rl = limiter(t);
  const sent: number[] = [];
  for (let i = 0; i < 50; i++) {
    const tk = await rl.acquire(ORDER, 'order');
    sent.push(t.now);
    tk.done();
  }
  const perWindow = new Map<number, number>();
  for (const s of sent) perWindow.set(Math.floor(s / 10_000), (perWindow.get(Math.floor(s / 10_000)) ?? 0) + 1);
  assert.ok(
    [...perWindow.values()].every((n) => n <= 8),
    JSON.stringify([...perWindow]),
  );
  assert.ok(rl.stats.delayed > 0);
});

test('429 and 418 stop everything until Retry-After', async () => {
  const t = { now: 1_000_000 };
  const rl = limiter(t);
  const tk = await rl.acquire(CANCEL, 'cancel');
  tk.done({ 'retry-after': '7' }, 429);
  assert.equal(rl.delayFor(CANCEL, 'cancel'), 7_000);
  assert.ok(rl.banned);
  const before = t.now;
  (await rl.acquire(CANCEL, 'cancel')).done();
  assert.ok(t.now - before >= 7_000);
});

test('fractions must be ordered', () => {
  assert.throws(() => new RateLimiter(DEFAULT_LIMITS, { softFraction: 0.9, cancelFraction: 0.8 }));
});
