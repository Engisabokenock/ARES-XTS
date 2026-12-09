// Three missed engine heartbeats -> cancel all open orders, once per silence.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { CancelAllOnSilence, HeartbeatMonitor } from '../orders/heartbeat.ts';

test('trips after more than three silent intervals, exactly once, and re-arms on a beat', () => {
  const h = new HeartbeatMonitor({ intervalMs: 1000, missed: 3 });
  assert.equal(h.check(10_000), false); // not armed before the engine connects
  h.beat(0);
  assert.equal(h.check(1_000), false);
  assert.equal(h.check(3_000), false); // exactly three intervals: still alive
  assert.equal(h.check(3_001), true);
  assert.equal(h.check(3_500), false); // the same silence never fires twice
  assert.equal(h.check(100_000), false);
  h.beat(100_000);
  assert.equal(h.check(103_001), true);
  h.disarm();
  assert.equal(h.check(1e9), false);
  assert.throws(() => new HeartbeatMonitor({ intervalMs: 0, missed: 3 }));
  assert.throws(() => new HeartbeatMonitor({ intervalMs: 1, missed: 0 }));
});

test('cancel-all is retried until it succeeds', async () => {
  let calls = 0;
  const c = new CancelAllOnSilence({
    cancelAll: async () => {
      calls += 1;
      if (calls < 3) throw new Error('network down');
    },
    retryMs: 1,
  });
  await c.trip('silence');
  assert.equal(calls, 3);
});

test('an engine that comes back stops the retries', async () => {
  let calls = 0;
  const c = new CancelAllOnSilence({
    cancelAll: async () => {
      calls += 1;
      throw new Error('down');
    },
    retryMs: 5,
  });
  const p = c.trip('silence');
  await new Promise((r) => setTimeout(r, 12));
  c.recovered();
  await p;
  const n = calls;
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(calls, n);
});
