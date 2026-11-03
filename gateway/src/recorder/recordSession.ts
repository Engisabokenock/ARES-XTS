// Wires a market source to the book sync and the daily recorder.
// Every message is recorded as received; sync events (snapshots, gaps,
// reconnects) are recorded alongside so data quality can be measured later.

import { BookSync } from '../market-data/orderBook.ts';
import type { MarketSource } from '../market-data/source.ts';
import type { AggTrade, DepthUpdate, RawRecord } from '../types.ts';
import { DailyRecorder } from './recorder.ts';

export interface SessionStats {
  depth: number;
  trades: number;
  gaps: number;
  snapshots: number;
  syncs: number;
  disconnects: number;
  checkpoints: number;
}

export interface SessionOptions {
  dir: string;
  symbol: string;
  flushMs: number;
  checkpointMs: number; // REST checkpoint interval in source time; 0 disables
}

export class RecordSession {
  readonly sync = new BookSync();
  readonly recorder: DailyRecorder;
  readonly stats: SessionStats = {
    depth: 0,
    trades: 0,
    gaps: 0,
    snapshots: 0,
    syncs: 0,
    disconnects: 0,
    checkpoints: 0,
  };
  lastDepthWallMs = Date.now(); // wall clock of the last depth event, for the silence exit
  private snapshotInFlight = false;
  private checkpointInFlight = false;
  private lastCheckpointT: number | null = null;
  private readonly checkpointMs: number;
  private generation = 0; // bumps on every reset so stale snapshot replies are ignored
  private stopped = false;
  private lastT = 0; // latest t written

  constructor(
    private readonly source: MarketSource,
    opts: SessionOptions,
    private readonly retryMs = 500,
  ) {
    this.checkpointMs = opts.checkpointMs;
    this.recorder = new DailyRecorder({
      dir: opts.dir,
      symbol: opts.symbol,
      venue: source.venue,
      flushMs: opts.flushMs,
      onRotate: (_day, t) => this.writeLocalSnapshot(t),
    });
  }

  start(): void {
    this.write({ k: 'status', t: this.now(), event: 'start' });
    this.source.start({
      onOpen: () => {
        this.write({ k: 'status', t: this.now(), event: 'connect' });
        this.resetSync();
      },
      onDepth: (ev, t) => this.onDepth(ev, t),
      onTrade: (ev, t) => this.onTrade(ev, t),
      onClose: (reason) => {
        this.stats.disconnects += 1;
        this.write({ k: 'status', t: this.now(), event: 'disconnect', detail: reason });
        this.resetSync();
      },
      onWatchdog: () => this.write({ k: 'status', t: this.now(), event: 'watchdog', detail: 'stream silent' }),
    });
  }

  async stop(): Promise<void> {
    if (this.stopped) return;
    this.source.stop();
    // Written before `stopped` is set: write() drops everything after that.
    this.write({ k: 'status', t: this.now(), event: 'stop' });
    this.stopped = true;
    await this.recorder.close();
  }

  private write(rec: RawRecord): void {
    if (this.stopped) return;
    this.lastT = Math.max(this.lastT, rec.t);
    this.recorder.write(rec);
  }

  // Never earlier than a record already written: receive times can lead the source clock
  // (stamped latency, or the wall clock stepping back), and a stop stamped before them
  // would end the recording before its last events.
  private now(): number {
    return Math.max(this.source.now(), this.lastT);
  }

  private resetSync(): void {
    this.sync.reset();
    this.generation += 1;
  }

  private onDepth(ev: DepthUpdate, t: number): void {
    this.stats.depth += 1;
    this.lastDepthWallMs = Date.now();
    this.write({ k: 'depth', t, E: ev.E, U: ev.U, u: ev.u, b: ev.b, a: ev.a });
    this.maybeCheckpoint(t);
    const r = this.sync.onDepth(ev);
    if (r.kind === 'buffered' && r.first) {
      this.requestSnapshot();
    } else if (r.kind === 'gap') {
      this.stats.gaps += 1;
      this.generation += 1;
      this.write({ k: 'gap', t, reason: 'update id gap', expected: r.expected, got: r.got });
      this.requestSnapshot();
    } else if (r.kind === 'overflow') {
      this.generation += 1;
      this.write({ k: 'gap', t, reason: 'buffer overflow while waiting for a snapshot' });
    }
  }

  private onTrade(ev: AggTrade, t: number): void {
    this.stats.trades += 1;
    this.write({ k: 'trade', t, E: ev.E, T: ev.T, a: ev.a, f: ev.f, l: ev.l, p: ev.p, q: ev.q, m: ev.m });
  }

  private requestSnapshot(): void {
    if (this.snapshotInFlight || this.stopped) return;
    this.snapshotInFlight = true;
    const gen = this.generation;
    this.source
      .fetchSnapshot()
      .then((snap) => {
        this.snapshotInFlight = false;
        if (this.stopped) return;
        if (gen !== this.generation || this.sync.state === 'synced') {
          // The book was reset while the request was in flight; ask again.
          if (this.sync.state === 'buffering') this.requestSnapshot();
          return;
        }
        this.stats.snapshots += 1;
        this.write({
          k: 'snapshot',
          t: this.now(),
          source: 'rest',
          lastUpdateId: snap.lastUpdateId,
          bids: snap.bids,
          asks: snap.asks,
        });
        const r = this.sync.onSnapshot(snap);
        if (r.kind === 'synced') {
          this.stats.syncs += 1;
          this.write({ k: 'status', t: this.now(), event: 'synced', detail: `lastUpdateId ${r.lastUpdateId}` });
        } else if (r.kind === 'too_old') {
          setTimeout(() => this.requestSnapshot(), this.retryMs);
        } else {
          this.stats.gaps += 1;
          this.generation += 1;
          this.write({
            k: 'gap',
            t: this.now(),
            reason: 'gap after snapshot',
            expected: r.expected,
            got: r.got,
          });
          this.requestSnapshot();
        }
      })
      .catch((err: unknown) => {
        this.snapshotInFlight = false;
        this.write({ k: 'status', t: this.now(), event: 'error', detail: `snapshot: ${String(err)}` });
        if (!this.stopped) setTimeout(() => this.requestSnapshot(), Math.max(this.retryMs, 2_000));
      });
  }

  // Driven by event time rather than a timer, so it follows the mock's simulated clock too.
  private maybeCheckpoint(t: number): void {
    if (this.checkpointMs <= 0 || this.sync.state !== 'synced') return;
    if (this.lastCheckpointT === null) {
      this.lastCheckpointT = t;
      return;
    }
    if (t - this.lastCheckpointT < this.checkpointMs || this.checkpointInFlight) return;
    this.lastCheckpointT = t;
    this.checkpointInFlight = true;
    this.source
      .fetchSnapshot()
      .then((snap) => {
        this.checkpointInFlight = false;
        this.stats.checkpoints += 1;
        this.write({
          k: 'checkpoint',
          t: this.now(),
          lastUpdateId: snap.lastUpdateId,
          bids: snap.bids,
          asks: snap.asks,
        });
      })
      .catch((err: unknown) => {
        this.checkpointInFlight = false;
        this.write({ k: 'status', t: this.now(), event: 'error', detail: `checkpoint: ${String(err)}` });
      });
  }

  private writeLocalSnapshot(t: number): void {
    if (this.sync.state !== 'synced') return;
    const snap = this.sync.book.toSnapshot(this.sync.lastUpdateId);
    this.recorder.write({
      k: 'snapshot',
      t,
      source: 'local',
      lastUpdateId: snap.lastUpdateId,
      bids: snap.bids,
      asks: snap.asks,
    });
  }
}
