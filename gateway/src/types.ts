// Binance spot wire types and the record format of the daily recordings.

export type PriceLevel = [price: string, qty: string];

export interface DepthUpdate {
  e: 'depthUpdate';
  E: number; // event time, ms
  s: string;
  U: number; // first update id in this event
  u: number; // final update id in this event
  b: PriceLevel[];
  a: PriceLevel[];
}

export interface AggTrade {
  e: 'aggTrade';
  E: number;
  s: string;
  a: number; // aggregate trade id, consecutive
  p: string;
  q: string;
  f: number;
  l: number;
  T: number; // trade time, ms
  m: boolean; // buyer is the maker: true means an aggressive sell
}

export interface DepthSnapshot {
  lastUpdateId: number;
  bids: PriceLevel[];
  asks: PriceLevel[];
}

export const RECORD_FORMAT_VERSION = 1;

// One JSON object per line in data/raw/<SYMBOL>/<YYYY-MM-DD>.ndjson.gz.
// `t` is the local receive time in ms (UTC); exchange times stay in E and T.
// Every depth event is written as received, before sync logic, so the Python
// replay can re-run the documented sync procedure from the file alone.
export type RawRecord =
  | { k: 'meta'; t: number; symbol: string; venue: string; version: number }
  | { k: 'depth'; t: number; E: number; U: number; u: number; b: PriceLevel[]; a: PriceLevel[] }
  | { k: 'trade'; t: number; E: number; T: number; a: number; f: number; l: number; p: string; q: string; m: boolean }
  | { k: 'snapshot'; t: number; source: 'rest' | 'local'; lastUpdateId: number; bids: PriceLevel[]; asks: PriceLevel[] }
  // REST snapshot taken every 10 minutes while synced. It is never applied to
  // the book: the replay must reproduce it from the depth events alone.
  | { k: 'checkpoint'; t: number; lastUpdateId: number; bids: PriceLevel[]; asks: PriceLevel[] }
  | { k: 'gap'; t: number; reason: string; expected?: number; got?: number }
  | { k: 'status'; t: number; event: StatusEvent; detail?: string };

export type StatusEvent = 'start' | 'stop' | 'connect' | 'disconnect' | 'watchdog' | 'synced' | 'error';
