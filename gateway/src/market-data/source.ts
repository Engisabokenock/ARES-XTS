// A market-data source: the live Binance stream or the offline mock exchange.

import type { AggTrade, DepthSnapshot, DepthUpdate } from '../types.ts';

export interface SourceHandlers {
  onOpen(): void;
  onDepth(ev: DepthUpdate, tRecv: number): void;
  onTrade(ev: AggTrade, tRecv: number): void;
  onClose(reason: string): void;
  onWatchdog(): void;
}

export interface MarketSource {
  readonly venue: string;
  start(handlers: SourceHandlers): void;
  stop(): void;
  fetchSnapshot(): Promise<DepthSnapshot>;
  now(): number;
}
