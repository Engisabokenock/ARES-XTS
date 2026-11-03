// Local L2 book and Binance's documented diff-depth synchronisation:
//   1. Buffer depth events from the stream; note U of the first one.
//   2. Fetch a REST snapshot; if its lastUpdateId is older than that U, fetch again.
//   3. Drop buffered events with u <= lastUpdateId; apply the rest.
//   4. Afterwards, an event with U > local id + 1 is a gap: discard the book, start again.
// strategy/ares/data/replay.py re-implements the same rules to check recordings.

import type { DepthSnapshot, DepthUpdate, PriceLevel } from '../types.ts';

export class L2Book {
  readonly bids = new Map<string, string>();
  readonly asks = new Map<string, string>();

  clear(): void {
    this.bids.clear();
    this.asks.clear();
  }

  load(snap: DepthSnapshot): void {
    this.clear();
    applyLevels(this.bids, snap.bids);
    applyLevels(this.asks, snap.asks);
  }

  apply(ev: DepthUpdate): void {
    applyLevels(this.bids, ev.b);
    applyLevels(this.asks, ev.a);
  }

  bestBid(): number {
    let best = -Infinity;
    for (const p of this.bids.keys()) best = Math.max(best, Number(p));
    return best;
  }

  bestAsk(): number {
    let best = Infinity;
    for (const p of this.asks.keys()) best = Math.min(best, Number(p));
    return best;
  }

  crossed(): boolean {
    return this.bids.size > 0 && this.asks.size > 0 && this.bestBid() >= this.bestAsk();
  }

  toSnapshot(lastUpdateId: number): DepthSnapshot {
    const side = (m: Map<string, string>, desc: boolean): PriceLevel[] =>
      [...m.entries()].sort((x, y) => (desc ? Number(y[0]) - Number(x[0]) : Number(x[0]) - Number(y[0])));
    return { lastUpdateId, bids: side(this.bids, true), asks: side(this.asks, false) };
  }
}

function applyLevels(side: Map<string, string>, levels: PriceLevel[]): void {
  for (const [p, q] of levels) {
    if (Number(q) === 0) side.delete(p);
    else side.set(p, q);
  }
}

export type DepthResult =
  | { kind: 'buffered'; first: boolean }
  | { kind: 'applied' }
  | { kind: 'stale' }
  | { kind: 'gap'; expected: number; got: number }
  | { kind: 'overflow' };

export type SnapshotResult =
  | { kind: 'synced'; lastUpdateId: number; applied: number }
  | { kind: 'too_old'; lastUpdateId: number; firstU: number }
  | { kind: 'gap'; expected: number; got: number };

export class BookSync {
  readonly book = new L2Book();
  state: 'buffering' | 'synced' = 'buffering';
  lastUpdateId = 0;
  private buffer: DepthUpdate[] = [];
  private firstU: number | null = null;

  constructor(private readonly maxBuffer = 20_000) {}

  reset(): void {
    this.state = 'buffering';
    this.buffer = [];
    this.firstU = null;
    this.lastUpdateId = 0;
    this.book.clear();
  }

  onDepth(ev: DepthUpdate): DepthResult {
    if (this.state === 'buffering') {
      if (this.buffer.length >= this.maxBuffer) {
        this.reset();
        return { kind: 'overflow' };
      }
      const first = this.firstU === null;
      if (first) this.firstU = ev.U;
      this.buffer.push(ev);
      return { kind: 'buffered', first };
    }
    if (ev.u <= this.lastUpdateId) return { kind: 'stale' };
    if (ev.U > this.lastUpdateId + 1) {
      const expected = this.lastUpdateId + 1;
      this.reset();
      this.firstU = ev.U;
      this.buffer.push(ev);
      return { kind: 'gap', expected, got: ev.U };
    }
    this.book.apply(ev);
    this.lastUpdateId = ev.u;
    return { kind: 'applied' };
  }

  onSnapshot(snap: DepthSnapshot): SnapshotResult {
    if (this.firstU !== null && snap.lastUpdateId < this.firstU) {
      return { kind: 'too_old', lastUpdateId: snap.lastUpdateId, firstU: this.firstU };
    }
    this.book.load(snap);
    this.lastUpdateId = snap.lastUpdateId;
    const pending = this.buffer.filter((ev) => ev.u > snap.lastUpdateId);
    this.buffer = [];
    this.firstU = null;
    this.state = 'synced';
    let applied = 0;
    for (const ev of pending) {
      const r = this.onDepth(ev);
      if (r.kind === 'gap') return { kind: 'gap', expected: r.expected, got: r.got };
      if (r.kind === 'applied') applied += 1;
    }
    return { kind: 'synced', lastUpdateId: this.lastUpdateId, applied };
  }
}
