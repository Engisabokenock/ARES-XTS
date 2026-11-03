import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

import { DailyRecorder, utcDay } from '../recorder/recorder.ts';
import { readRecording } from './helpers.ts';

test('utcDay uses UTC, not local time', () => {
  assert.equal(utcDay(Date.UTC(2026, 10, 2, 23, 59, 59, 999)), '2026-11-02');
  assert.equal(utcDay(Date.UTC(2026, 10, 3, 0, 0, 0, 0)), '2026-11-03');
});

test('rotates at UTC midnight, writes meta first, appends on restart', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'ares-rec-'));
  try {
    const rotations: string[] = [];
    const rec = new DailyRecorder({
      dir,
      symbol: 'btcusdt',
      venue: 'mock',
      flushMs: 0,
      onRotate: (d) => rotations.push(d),
    });
    const t0 = Date.UTC(2026, 10, 2, 23, 59, 59, 900);
    rec.write({ k: 'status', t: t0, event: 'start' });
    rec.write({ k: 'gap', t: t0 + 50, reason: 'x' });
    rec.write({ k: 'status', t: t0 + 200, event: 'stop' }); // next UTC day
    await rec.close();
    assert.deepEqual(rotations, ['2026-11-02', '2026-11-03']);

    const day1 = readRecording(join(dir, 'BTCUSDT', '2026-11-02.ndjson.gz'));
    const day2 = readRecording(join(dir, 'BTCUSDT', '2026-11-03.ndjson.gz'));
    assert.deepEqual(
      day1.map((r) => r.k),
      ['meta', 'status', 'gap'],
    );
    assert.deepEqual(
      day2.map((r) => r.k),
      ['meta', 'status'],
    );

    // A second session on the same day appends another gzip member.
    const again = new DailyRecorder({ dir, symbol: 'BTCUSDT', venue: 'mock', flushMs: 0 });
    again.write({ k: 'status', t: t0 + 300, event: 'start' });
    await again.close();
    assert.deepEqual(
      readRecording(join(dir, 'BTCUSDT', '2026-11-03.ndjson.gz')).map((r) => r.k),
      ['meta', 'status', 'meta', 'status'],
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
