// Market data to the engine: the documented book sync (market-data/orderBook.ts)
// turned into wire messages. While synced, every applied depth event goes out
// as `depth` and every trade as `trade`; each (re)sync sends the full book as
// `snapshot`; a gap or disconnect sends `status` connected=false, so the
// engine's staleness guard pulls quotes until the book is whole again.

import { BookSync } from './market-data/orderBook.ts';
import type { SourceHandlers } from './market-data/source.ts';
import type { WireMessage } from './protocol.ts';
import type { AggTrade, DepthSnapshot, DepthUpdate } from './types.ts';

export interface MarketFeedOptions {
  venue: string;
  symbol: string;
  fetchSnapshot: () => Promise<DepthSnapshot>;
  send: (msg: WireMessage) => void;
  retryMs?: number;
  now?: () => number;
  log?: (m: string) => void;
}

export class MarketFeed implements SourceHandlers {
  readonly sync = new BookSync();
  readonly stats = { depth: 0, trades: 0, snapshots: 0, gaps: 0 };
  private generation = 0;
  private inFlight = false;
  private stopped = false;
  private readonly now: () => number;

  constructor(private readonly o: MarketFeedOptions) {
    this.now = o.now ?? Date.now;
  }

  stop(): void {
    this.stopped = true;
  }

  private stamp(ts: number): Pick<WireMessage, 'v' | 'ts' | 'rts' | 'lat'> {
    return { v: 1, ts, rts: this.now(), lat: [] };
  }

  private status(connected: boolean, message: string): void {
    const t = this.now();
    this.o.send({ ...this.stamp(t), type: 'status', connected, venue: this.o.venue, symbol: this.o.symbol, message });
  }

  onOpen(): void {
    this.reset('connected: syncing the book');
  }

  onClose(reason: string): void {
    this.reset(`disconnected: ${reason}`);
  }

  onWatchdog(): void {
    this.reset('watchdog: no market data');
  }

  onDepth(ev: DepthUpdate): void {
    const r = this.sync.onDepth(ev);
    if (r.kind === 'buffered' && r.first) this.requestSnapshot();
    else if (r.kind === 'applied') {
      this.stats.depth += 1;
      this.o.send({ ...this.stamp(ev.E), type: 'depth', bids: ev.b, asks: ev.a });
    } else if (r.kind === 'gap' || r.kind === 'overflow') {
      this.stats.gaps += 1;
      this.generation++;
      this.status(false, 'book gap: resyncing');
      this.requestSnapshot();
    }
  }

  onTrade(ev: AggTrade): void {
    if (this.sync.state !== 'synced') return;
    this.stats.trades += 1;
    this.o.send({ ...this.stamp(ev.T), type: 'trade', price: ev.p, qty: ev.q, side: ev.m ? -1 : 1 });
  }

  // The book is unusable until the next sync completes.
  private reset(message: string): void {
    this.generation++;
    this.sync.reset();
    this.inFlight = false;
    this.status(false, message);
  }

  private requestSnapshot(): void {
    if (this.inFlight || this.stopped) return;
    this.inFlight = true;
    const gen = this.generation;
    this.o
      .fetchSnapshot()
      .then((snap) => {
        this.inFlight = false;
        if (gen !== this.generation || this.stopped || this.sync.state === 'synced') return;
        const r = this.sync.onSnapshot(snap);
        if (r.kind === 'synced') {
          this.stats.snapshots += 1;
          const s = this.sync.book.toSnapshot(this.sync.lastUpdateId);
          this.o.send({
            ...this.stamp(this.now()),
            type: 'snapshot',
            lastUpdateId: s.lastUpdateId,
            bids: s.bids,
            asks: s.asks,
          });
          this.status(true, 'synced');
        } else {
          setTimeout(() => this.requestSnapshot(), this.o.retryMs ?? 500);
        }
      })
      .catch((e) => {
        this.inFlight = false;
        this.o.log?.(`snapshot failed: ${String(e)}`);
        setTimeout(() => this.requestSnapshot(), this.o.retryMs ?? 500);
      });
  }
}
