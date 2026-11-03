// Live Binance spot market data: <symbol>@depth@100ms + <symbol>@aggTrade on one combined stream.

import { fetchDepthSnapshot, streamUrl, type LiveVenue } from '../binance/client.ts';
import type { AggTrade, DepthSnapshot, DepthUpdate } from '../types.ts';
import type { MarketSource, SourceHandlers } from './source.ts';
import { ReconnectingStream, type StreamOptions } from './websocket.ts';

export class BinanceSource implements MarketSource {
  private stream: ReconnectingStream | null = null;

  constructor(
    readonly venueName: LiveVenue,
    private readonly symbol: string,
    private readonly streamOptions: StreamOptions,
    private readonly snapshotLimit: number,
  ) {}

  get venue(): string {
    return this.venueName;
  }

  now(): number {
    return Date.now();
  }

  start(h: SourceHandlers): void {
    this.stream = new ReconnectingStream(
      streamUrl(this.venueName, this.symbol),
      {
        onOpen: () => h.onOpen(),
        onClose: (reason) => h.onClose(reason),
        onWatchdog: () => h.onWatchdog(),
        onMessage: (data, tRecv) => {
          const msg = JSON.parse(data) as { stream?: string; data?: DepthUpdate | AggTrade };
          const ev = msg.data;
          if (!ev) return;
          if (ev.e === 'depthUpdate') h.onDepth(ev, tRecv);
          else if (ev.e === 'aggTrade') h.onTrade(ev, tRecv);
        },
      },
      this.streamOptions,
    );
    this.stream.start();
  }

  stop(): void {
    this.stream?.stop();
    this.stream = null;
  }

  fetchSnapshot(): Promise<DepthSnapshot> {
    return fetchDepthSnapshot(this.venueName, this.symbol, this.snapshotLimit);
  }
}
