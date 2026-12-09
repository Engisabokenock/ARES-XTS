// The dashboard page's pure parts: the bounded history and the axis arithmetic.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import type { DashboardState } from '../types.ts';
import { History, sampleOf, type Sample } from '../ui/history.ts';
import { extent, niceTicks, tickLabel, timeLabel } from '../ui/scale.ts';

const STATE = JSON.parse(
  readFileSync(new URL('../../../docs/contracts/dashboard_state.example.json', import.meta.url), 'utf8'),
) as DashboardState;

const at = (t: number): Sample => ({ ...sampleOf(STATE), t });

test('a sample carries what the charts draw', () => {
  const s = sampleOf(STATE);
  assert.equal(s.t, STATE.ts_ms);
  assert.equal(s.micro, 67000.016);
  assert.equal(s.quoteBid, 66925.0);
  assert.ok(Math.abs(s.pnl - (1.25 - 0.4 - 0.31)) < 1e-12);
  assert.deepEqual(s.pi, [0.92, 0.07, 0.01]);
  // A side with no size has no quote line.
  assert.equal(sampleOf({ ...STATE, quotes: { ...STATE.quotes, ask_btc: 0 } }).quoteAsk, null);
});

test('history is a bounded ring in time order', () => {
  const h = new History(5);
  for (let i = 0; i < 12; i++) h.push(at(1000 + i * 500));
  assert.equal(h.size, 5);
  assert.deepEqual(
    h.samples().map((s) => s.t),
    [4500, 5000, 5500, 6000, 6500],
  );
  assert.deepEqual(
    h.samples(1000).map((s) => s.t),
    [5500, 6000, 6500],
  );
  assert.equal(h.last()?.t, 6500);
  // Time going backwards (a replay restart) starts again.
  h.push(at(10));
  assert.deepEqual(
    h.samples().map((s) => s.t),
    [10],
  );
  assert.throws(() => new History(1));
});

test('axis ticks are round and cover the data', () => {
  assert.deepEqual(niceTicks(0, 1, 2), [0, 0.5, 1]);
  assert.deepEqual(niceTicks(0, 1, 5), [0, 0.2, 0.4, 0.6, 0.8, 1]);
  assert.deepEqual(niceTicks(-0.0003, 0.0003, 3), [-0.0002, 0, 0.0002]);
  const t = niceTicks(66990.13, 67012.9, 4);
  assert.ok(t.length >= 3 && t.length <= 7);
  assert.ok(t.every((v) => v >= 66990.13 && v <= 67012.9 + 1e-9));
  assert.ok(t.every((v) => Math.abs(v / 5 - Math.round(v / 5)) < 1e-9));
  assert.equal(tickLabel(0.0002, [0, 0.0002]), '0.0002');
  assert.equal(tickLabel(67000, [66990, 67000]), '67000');
  assert.equal(timeLabel(Date.UTC(2026, 11, 8, 9, 5, 7)), '09:05:07');
  assert.deepEqual(extent([null, 2, 5, Number.NaN]), { min: 2, max: 5 });
  assert.deepEqual(extent([], [0]), { min: -1, max: 1 });
  assert.deepEqual(extent([], []), { min: 0, max: 1 });
  const flat = extent([67000, 67000]);
  assert.ok(flat.min < 67000 && flat.max > 67000);
  assert.deepEqual(extent([1], [-3, 4]), { min: -3, max: 4 });
});
