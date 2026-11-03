import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { BookSync } from '../market-data/orderBook.ts';
import { MockSource, type MockOptions } from '../market-data/mockSource.ts';
import type { MarketSource, SourceHandlers } from '../market-data/source.ts';
import { RecordSession } from '../recorder/recordSession.ts';
import type { AggTrade, DepthSnapshot, DepthUpdate, RawRecord } from '../types.ts';
import { readRecording } from './helpers.ts';

// Replays a recording with the same sync rules, the way the Python pipeline does.
// Also captures the book whenever it lands exactly on a checkpoint's update id.
function replay(records: RawRecord[]) {
  const s = new BookSync();
  const want = new Set(records.flatMap((r) => (r.k === 'checkpoint' ? [r.lastUpdateId] : [])));
  const atCheckpoint = new Map<number, DepthSnapshot>();
  for (const r of records) {
    if (r.k === 'status' && (r.event === 'connect' || r.event === 'disconnect')) s.reset();
    else if (r.k === 'depth') {
      const res = s.onDepth({ e: 'depthUpdate', E: r.E, s: '', U: r.U, u: r.u, b: r.b, a: r.a });
      if (res.kind === 'applied' && want.has(s.lastUpdateId))
        atCheckpoint.set(s.lastUpdateId, s.book.toSnapshot(s.lastUpdateId));
    } else if (r.k === 'snapshot') s.onSnapshot(r);
  }
  return { sync: s, atCheckpoint };
}

// Passes everything through and keeps a copy of what the exchange sent.
class TapSource implements MarketSource {
  readonly sent: (DepthUpdate | AggTrade)[] = [];
  constructor(private readonly inner: MockSource) {}
  get venue() {
    return this.inner.venue;
  }
  now() {
    return this.inner.now();
  }
  stop() {
    this.inner.stop();
  }
  fetchSnapshot() {
    return this.inner.fetchSnapshot();
  }
  start(h: SourceHandlers) {
    this.inner.start({
      ...h,
      onDepth: (ev, t) => {
        this.sent.push(ev);
        h.onDepth(ev, t);
      },
      onTrade: (ev, t) => {
        this.sent.push(ev);
        h.onTrade(ev, t);
      },
    });
  }
}

async function runMock(opts: MockOptions, checkpointMs = 0) {
  const dir = mkdtempSync(join(tmpdir(), 'ares-session-'));
  let done!: () => void;
  const finished = new Promise<void>((r) => (done = r));
  const mock = new MockSource({ ...opts, onFinish: () => done() });
  const tap = new TapSource(mock);
  const session = new RecordSession(tap, { dir, symbol: 'BTCUSDT', flushMs: 0, checkpointMs }, 50);
  session.start();
  await finished;
  await session.stop();
  const files = readdirSync(join(dir, 'BTCUSDT')).sort();
  const byDay = files.map((f) => readRecording(join(dir, 'BTCUSDT', f)));
  rmSync(dir, { recursive: true, force: true });
  return { mock, tap, session, files, byDay, records: byDay.flat() };
}

const exchangeBook = (mock: MockSource) => {
  const s = mock.snapshot();
  return { lastUpdateId: s.lastUpdateId, bids: s.bids, asks: s.asks };
};

test('clean session: synced once, replayed book equals the exchange book', async () => {
  const { mock, session, records } = await runMock({ seed: 3, maxSteps: 1500 });
  assert.equal(session.stats.gaps, 0);
  assert.equal(session.stats.syncs, 1);
  assert.equal(records[0].k, 'meta');
  const last = records.at(-1)!;
  assert.ok(last.k === 'status' && last.event === 'stop', 'a clean shutdown ends with a stop record');
  // Records carry receive latency ahead of the source clock; the stop must not precede them.
  assert.equal(last.t, Math.max(...records.map((r) => r.t)), 'the stop is the latest time in the recording');
  const { sync } = replay(records);
  assert.equal(sync.state, 'synced');
  assert.equal(sync.lastUpdateId, mock.updateId);
  assert.deepEqual(sync.book.toSnapshot(mock.updateId), exchangeBook(mock));
  assert.equal(sync.book.crossed(), false);
});

test('dropped event and disconnect: gap recorded, resynced, book still exact', async () => {
  const { mock, session, records } = await runMock({
    seed: 5,
    maxSteps: 2000,
    dropSteps: [400],
    disconnectSteps: [1200],
  });
  assert.equal(session.stats.gaps, 1);
  assert.equal(session.stats.disconnects, 1);
  assert.equal(session.stats.syncs, 3); // initial, after the gap, after the reconnect
  const kinds = records.map((r) => r.k);
  const gapAt = kinds.indexOf('gap');
  assert.ok(gapAt > 0 && kinds.indexOf('snapshot', gapAt) > gapAt);
  assert.ok(records.some((r) => r.k === 'status' && r.event === 'disconnect'));
  const { sync } = replay(records);
  assert.equal(sync.state, 'synced');
  assert.deepEqual(sync.book.toSnapshot(mock.updateId), exchangeBook(mock));
});

test('record round-trip: every event the exchange sent comes back identical, in order', async () => {
  const { tap, records } = await runMock({ seed: 9, maxSteps: 800 });
  const back = records.flatMap((r): (DepthUpdate | AggTrade)[] => {
    if (r.k === 'depth') return [{ e: 'depthUpdate', E: r.E, s: 'BTCUSDT', U: r.U, u: r.u, b: r.b, a: r.a }];
    if (r.k === 'trade')
      return [{ e: 'aggTrade', E: r.E, s: 'BTCUSDT', a: r.a, p: r.p, q: r.q, f: r.f, l: r.l, T: r.T, m: r.m }];
    return [];
  });
  assert.ok(tap.sent.length > 800);
  assert.deepEqual(back, tap.sent);
  const ids = back.flatMap((e) => (e.e === 'aggTrade' ? [e.a] : []));
  ids.slice(1).forEach((id, i) => assert.equal(id, ids[i] + 1));
});

test('rotation at UTC midnight on the fake clock: the new day replays on its own', async () => {
  const start = Date.UTC(2026, 10, 2, 23, 59, 0);
  const { mock, files, byDay } = await runMock({ seed: 11, startMs: start, maxSteps: 1200 }); // 120 s simulated
  assert.deepEqual(files, ['2026-11-02.ndjson.gz', '2026-11-03.ndjson.gz']);
  const [day1, day2] = byDay;
  assert.ok(day1.every((r) => r.t < Date.UTC(2026, 10, 3)));
  assert.ok(day2.every((r) => r.t >= Date.UTC(2026, 10, 3)));
  assert.equal(day2[0].k, 'meta');
  assert.ok(day2[1].k === 'snapshot' && day2[1].source === 'local');
  // No REST call needed: the local snapshot plus the day's events give the exact book.
  const { sync } = replay(day2);
  assert.equal(sync.state, 'synced');
  assert.deepEqual(sync.book.toSnapshot(mock.updateId), exchangeBook(mock));
});

test('checkpoints every interval; replay reproduces each one', async () => {
  const { session, records } = await runMock({ seed: 13, maxSteps: 3000, dropSteps: [1700] }, 30_000); // 300 s, 30 s checkpoints
  const cps = records.filter((r): r is Extract<RawRecord, { k: 'checkpoint' }> => r.k === 'checkpoint');
  assert.equal(cps.length, session.stats.checkpoints);
  assert.ok(cps.length >= 8, `only ${cps.length} checkpoints`);
  const { atCheckpoint } = replay(records);
  for (const cp of cps) {
    const got = atCheckpoint.get(cp.lastUpdateId);
    assert.ok(got, `replay never reached checkpoint ${cp.lastUpdateId}`);
    assert.deepEqual(got, { lastUpdateId: cp.lastUpdateId, bids: cp.bids, asks: cp.asks });
  }
});
