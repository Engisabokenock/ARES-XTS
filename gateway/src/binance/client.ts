// Binance spot public endpoints: combined market-data stream and REST depth snapshot.

import type { DepthSnapshot } from '../types.ts';

export type LiveVenue = 'mainnet' | 'testnet';

export const VENUES: Record<LiveVenue, { ws: string; rest: string }> = {
  mainnet: { ws: 'wss://stream.binance.com:9443', rest: 'https://api.binance.com' },
  testnet: { ws: 'wss://stream.testnet.binance.vision', rest: 'https://testnet.binance.vision' },
};

export function streamUrl(venue: LiveVenue, symbol: string): string {
  const s = symbol.toLowerCase();
  return `${VENUES[venue].ws}/stream?streams=${s}@depth@100ms/${s}@aggTrade`;
}

// Weight 50 at limit 1000 (Binance request-weight table); called on (re)sync and checkpoints.
export async function fetchDepthSnapshot(
  venue: LiveVenue,
  symbol: string,
  limit: number,
  fetchImpl: typeof fetch = fetch,
): Promise<DepthSnapshot> {
  const url = `${VENUES[venue].rest}/api/v3/depth?symbol=${symbol.toUpperCase()}&limit=${limit}`;
  const res = await fetchImpl(url, { signal: AbortSignal.timeout(10_000) });
  if (!res.ok) throw new Error(`depth snapshot HTTP ${res.status}: ${await res.text()}`);
  const body = (await res.json()) as DepthSnapshot;
  if (typeof body.lastUpdateId !== 'number' || !Array.isArray(body.bids) || !Array.isArray(body.asks)) {
    throw new Error('depth snapshot: unexpected body');
  }
  return body;
}
