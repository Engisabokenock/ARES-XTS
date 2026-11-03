// Offline mock exchange with Binance's diff-depth semantics (consecutive update
// ids, REST snapshots that lag the request, consecutive aggTrade ids). It is
// deterministic for a given seed, so tests and the Python pipeline can check
// a recording against the exchange's true book.
//
// Faults can be injected to exercise the sync logic: dropped depth events
// (a gap), disconnects, and silences that trip the watchdog.

import type { AggTrade, DepthSnapshot, DepthUpdate, PriceLevel } from '../types.ts';
import type { MarketSource, SourceHandlers } from './source.ts';

export interface MockOptions {
  symbol?: string;
  seed?: number;
  startMs?: number;
  stepMs?: number; // simulated time between depth events
  realtime?: boolean; // pace steps with real timers instead of running flat out
  maxSteps?: number; // stop after this many steps (fast mode)
  midTicks?: number; // starting mid price in ticks of 0.01
  dropSteps?: number[]; // steps whose depth event is not delivered
  disconnectSteps?: number[]; // steps at which the connection drops and reconnects
  snapshotLagSteps?: number; // REST snapshot is taken 1 step after the request, delivered after this many
  onFinish?: () => void;
}

// mulberry32: small, fast, deterministic PRNG.
export function prng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const TICK = 0.01;
const px = (ticks: number): string => (ticks * TICK).toFixed(8);
const qty = (q: number): string => q.toFixed(8);

export class MockSource implements MarketSource {
  readonly venue = 'mock';
  readonly bids = new Map<number, number>(); // price ticks -> qty
  readonly asks = new Map<number, number>();
  updateId = 1_000_000;
  step = 0;
  private aggId = 5_000_000;
  private clock: number;
  private readonly rnd: () => number;
  private readonly o: Required<Omit<MockOptions, 'onFinish'>> & { onFinish?: () => void };
  private handlers: SourceHandlers | null = null;
  private running = false;
  private pending: {
    dueStep: number;
    takeStep: number;
    snap: DepthSnapshot | null;
    resolve: (s: DepthSnapshot) => void;
  }[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(opts: MockOptions = {}) {
    this.o = {
      symbol: 'BTCUSDT',
      seed: 1,
      startMs: Date.UTC(2026, 10, 2),
      stepMs: 100,
      realtime: false,
      maxSteps: Infinity,
      midTicks: 6_700_000,
      dropSteps: [],
      disconnectSteps: [],
      snapshotLagSteps: 3,
      ...opts,
    };
    this.rnd = prng(this.o.seed);
    this.clock = this.o.startMs;
    const mid = this.o.midTicks;
    for (let i = 1; i <= 40; i++) {
      this.bids.set(mid - i, this.size());
      this.asks.set(mid + i, this.size());
    }
  }

  now(): number {
    return this.clock;
  }

  start(h: SourceHandlers): void {
    this.handlers = h;
    this.running = true;
    h.onOpen();
    this.schedule();
  }

  stop(): void {
    this.running = false;
    if (this.timer) clearTimeout(this.timer);
  }

  fetchSnapshot(): Promise<DepthSnapshot> {
    return new Promise((resolve) => {
      this.pending.push({ dueStep: this.step + this.o.snapshotLagSteps, takeStep: this.step + 1, snap: null, resolve });
    });
  }

  snapshot(): DepthSnapshot {
    const side = (m: Map<number, number>, desc: boolean): PriceLevel[] =>
      [...m.entries()].sort((a, b) => (desc ? b[0] - a[0] : a[0] - b[0])).map(([p, q]) => [px(p), qty(q)]);
    return { lastUpdateId: this.updateId, bids: side(this.bids, true), asks: side(this.asks, false) };
  }

  private size(): number {
    return Math.round((0.001 + this.rnd() * 2) * 1e5) / 1e5;
  }

  private bestBid(): number {
    return Math.max(...this.bids.keys());
  }

  private bestAsk(): number {
    return Math.min(...this.asks.keys());
  }

  private schedule(): void {
    if (!this.running) return;
    if (this.step >= this.o.maxSteps) {
      this.running = false;
      this.o.onFinish?.();
      return;
    }
    this.timer = setTimeout(() => this.tick(), this.o.realtime ? this.o.stepMs : 0);
  }

  private tick(): void {
    if (!this.running || !this.handlers) return;
    const h = this.handlers;
    this.step += 1;
    this.clock += this.o.stepMs;

    if (this.o.disconnectSteps.includes(this.step)) {
      h.onClose('mock disconnect');
      this.clock += 2_000; // reconnect after 2 s of missed data
      this.evolve(); // the market keeps moving while we are away
      h.onOpen();
    }

    const ev = this.evolve();
    for (const p of this.pending) if (p.snap === null && this.step >= p.takeStep) p.snap = this.snapshot();
    if (!this.o.dropSteps.includes(this.step)) h.onDepth(ev, this.clock + 1 + Math.floor(this.rnd() * 20));
    if (this.rnd() < 0.3) h.onTrade(this.trade(), this.clock + 2);

    const due = this.pending.filter((p) => this.step >= p.dueStep && p.snap !== null);
    this.pending = this.pending.filter((p) => !due.includes(p));
    for (const p of due) p.resolve(p.snap!);
    this.schedule();
  }

  // One depth event: a few level changes, occasionally a price move.
  private evolve(): DepthUpdate {
    const b = new Map<number, number>();
    const a = new Map<number, number>();
    const n = 1 + Math.floor(this.rnd() * 4);
    for (let i = 0; i < n; i++) {
      const bid = this.rnd() < 0.5;
      const book = bid ? this.bids : this.asks;
      const out = bid ? b : a;
      const r = this.rnd();
      if (r < 0.15 && book.size > 20) {
        // Touch level consumed or cancelled: the price moves.
        const p = bid ? this.bestBid() : this.bestAsk();
        book.delete(p);
        out.set(p, 0);
      } else if (r < 0.3) {
        // New level inside the spread, never crossing the other side.
        const p = bid ? this.bestBid() + 1 : this.bestAsk() - 1;
        if (p < this.bestAsk() && p > this.bestBid()) {
          const q = this.size();
          book.set(p, q);
          out.set(p, q);
        }
      } else {
        const touch = bid ? this.bestBid() : this.bestAsk();
        const p = bid ? touch - Math.floor(this.rnd() * 30) : touch + Math.floor(this.rnd() * 30);
        const q = this.size();
        book.set(p, q);
        out.set(p, q);
      }
    }
    const changes = b.size + a.size;
    const U = this.updateId + 1;
    this.updateId += Math.max(changes, 1);
    return {
      e: 'depthUpdate',
      E: this.clock,
      s: this.o.symbol,
      U,
      u: this.updateId,
      b: [...b.entries()].map(([p, q]) => [px(p), qty(q)]),
      a: [...a.entries()].map(([p, q]) => [px(p), qty(q)]),
    };
  }

  private trade(): AggTrade {
    const sell = this.rnd() < 0.5;
    const p = sell ? this.bestBid() : this.bestAsk();
    this.aggId += 1;
    return {
      e: 'aggTrade',
      E: this.clock,
      s: this.o.symbol,
      a: this.aggId,
      p: px(p),
      q: qty(this.size() / 10),
      f: this.aggId * 3,
      l: this.aggId * 3 + 2,
      T: this.clock,
      m: sell,
    };
  }
}
