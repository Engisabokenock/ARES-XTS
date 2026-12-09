// The dashboard's memory of the stream: one sample per state event, in a fixed-size ring,
// so a page left open for days holds the same amount (default 2 h at 2 events a second).

import type { DashboardState } from '../types.ts';

export interface Sample {
  t: number; // exchange time, ms
  micro: number | null;
  bid: number | null;
  ask: number | null;
  quoteBid: number | null;
  quoteAsk: number | null;
  inventory: number;
  pnl: number; // realized + unrealized - fees, USDT
  pi: number[];
  entropy: number;
}

export function sampleOf(s: DashboardState): Sample {
  return {
    t: s.ts_ms,
    micro: s.book.microprice_usdt,
    bid: s.book.bid_usdt,
    ask: s.book.ask_usdt,
    quoteBid: s.quotes.bid_btc > 0 ? s.quotes.bid_usdt : null,
    quoteAsk: s.quotes.ask_btc > 0 ? s.quotes.ask_usdt : null,
    inventory: s.inventory_btc,
    pnl: s.pnl.realized_usdt + s.pnl.unrealized_usdt - s.pnl.fees_usdt,
    pi: s.regime.pi.slice(),
    entropy: s.regime.entropy,
  };
}

export class History {
  private readonly buf: (Sample | undefined)[];
  private head = 0; // next write position
  private n = 0;

  constructor(readonly capacity = 14_400) {
    if (!Number.isInteger(capacity) || capacity < 2) throw new Error('history capacity must be an integer >= 2');
    this.buf = new Array<Sample | undefined>(capacity);
  }

  get size(): number {
    return this.n;
  }

  // Appends a sample; an event whose exchange time went backwards (a replay restart, a
  // reconnect to another venue) starts the history again rather than drawing a loop.
  push(s: Sample): void {
    const last = this.last();
    if (last && s.t < last.t) this.clear();
    this.buf[this.head] = s;
    this.head = (this.head + 1) % this.capacity;
    this.n = Math.min(this.n + 1, this.capacity);
  }

  last(): Sample | undefined {
    return this.n === 0 ? undefined : this.buf[(this.head - 1 + this.capacity) % this.capacity];
  }

  clear(): void {
    this.buf.fill(undefined);
    this.head = 0;
    this.n = 0;
  }

  // Samples in time order, optionally only the last `spanMs` before the newest.
  samples(spanMs = Infinity): Sample[] {
    const out: Sample[] = [];
    const start = (this.head - this.n + this.capacity) % this.capacity;
    for (let i = 0; i < this.n; i++) {
      const s = this.buf[(start + i) % this.capacity];
      if (s) out.push(s);
    }
    if (!Number.isFinite(spanMs) || out.length === 0) return out;
    const from = out[out.length - 1].t - spanMs;
    let lo = 0;
    while (lo < out.length && out[lo].t < from) lo++;
    return out.slice(lo);
  }
}
