// Symbol trading rules from GET /api/v3/exchangeInfo, and the rounding that
// makes every order legal before it leaves the gateway.
//
// Rounding is always in the direction that makes the order less aggressive
// than the engine asked: a BUY price rounds down to the tick, a SELL price
// rounds up, and a quantity rounds down to the lot step. An order that is
// illegal after rounding (below the minimum quantity or notional, outside the
// price band) is refused locally with the rule it breaks, never sent.

import { cmp, dec, type Dec, fmt, isMultiple, isZero, mul, roundToStep, stepDecimals } from './decimal.ts';

export type Side = 'BUY' | 'SELL';

export interface SymbolRules {
  symbol: string;
  status: string;
  baseAsset: string;
  quoteAsset: string;
  tickSize: Dec;
  minPrice: Dec;
  maxPrice: Dec; // zero means no maximum
  stepSize: Dec;
  minQty: Dec;
  maxQty: Dec;
  marketStepSize: Dec;
  marketMinQty: Dec;
  marketMaxQty: Dec;
  minNotional: Dec; // zero means none
  applyMinToMarket: boolean;
  maxNotional: Dec; // zero means none
  orderTypes: string[];
  cancelReplaceAllowed: boolean;
}

interface RawFilter {
  filterType: string;
  [k: string]: unknown;
}

export interface RawSymbol {
  symbol: string;
  status: string;
  baseAsset: string;
  quoteAsset: string;
  orderTypes: string[];
  cancelReplaceAllowed?: boolean;
  filters: RawFilter[];
}

const str = (f: RawFilter | undefined, k: string, fallback = '0'): Dec => {
  const v = f?.[k];
  return dec(typeof v === 'string' ? v : fallback);
};

export function parseSymbolRules(raw: RawSymbol): SymbolRules {
  const f = (t: string): RawFilter | undefined => raw.filters.find((x) => x.filterType === t);
  const price = f('PRICE_FILTER');
  const lot = f('LOT_SIZE');
  if (!price || !lot) throw new Error(`${raw.symbol}: PRICE_FILTER and LOT_SIZE are required`);
  const mlot = f('MARKET_LOT_SIZE');
  const notional = f('NOTIONAL');
  const legacy = f('MIN_NOTIONAL');
  const stepSize = str(lot, 'stepSize');
  const tickSize = str(price, 'tickSize');
  if (isZero(stepSize) || isZero(tickSize)) throw new Error(`${raw.symbol}: tick and step must be positive`);
  const mStep = str(mlot, 'stepSize');
  return {
    symbol: raw.symbol,
    status: raw.status,
    baseAsset: raw.baseAsset,
    quoteAsset: raw.quoteAsset,
    tickSize,
    minPrice: str(price, 'minPrice'),
    maxPrice: str(price, 'maxPrice'),
    stepSize,
    minQty: str(lot, 'minQty'),
    maxQty: str(lot, 'maxQty'),
    // Binance reports MARKET_LOT_SIZE stepSize 0 when the LOT_SIZE step applies.
    marketStepSize: isZero(mStep) ? stepSize : mStep,
    marketMinQty: mlot ? str(mlot, 'minQty') : str(lot, 'minQty'),
    marketMaxQty: mlot ? str(mlot, 'maxQty') : str(lot, 'maxQty'),
    minNotional: notional ? str(notional, 'minNotional') : str(legacy, 'minNotional'),
    applyMinToMarket: notional ? notional.applyMinToMarket === true : legacy?.applyToMarket === true,
    maxNotional: str(notional, 'maxNotional'),
    orderTypes: raw.orderTypes,
    cancelReplaceAllowed: raw.cancelReplaceAllowed === true,
  };
}

export type Rounded = { ok: true; price: string; qty: string } | { ok: false; reason: string };

function inBounds(x: Dec, min: Dec, max: Dec): boolean {
  return cmp(x, min) >= 0 && (isZero(max) || cmp(x, max) <= 0);
}

// A post-only limit quote: price to the tick (passive direction), quantity down to the step.
export function roundQuote(r: SymbolRules, side: Side, price: string, qty: string): Rounded {
  if (r.status !== 'TRADING') return { ok: false, reason: `symbol status ${r.status}` };
  if (!r.orderTypes.includes('LIMIT_MAKER')) return { ok: false, reason: 'LIMIT_MAKER not allowed on this symbol' };
  const p = roundToStep(dec(price), r.tickSize, side === 'BUY' ? 'down' : 'up');
  const q = roundToStep(dec(qty), r.stepSize, 'down');
  if (p.units <= 0n) return { ok: false, reason: 'price rounds to zero' };
  if (!inBounds(p, r.minPrice, r.maxPrice))
    return { ok: false, reason: 'PRICE_FILTER: price outside [minPrice, maxPrice]' };
  if (q.units <= 0n || cmp(q, r.minQty) < 0)
    return { ok: false, reason: 'LOT_SIZE: quantity below minQty after rounding' };
  if (!isZero(r.maxQty) && cmp(q, r.maxQty) > 0) return { ok: false, reason: 'LOT_SIZE: quantity above maxQty' };
  const notional = mul(p, q);
  if (!isZero(r.minNotional) && cmp(notional, r.minNotional) < 0) {
    return { ok: false, reason: `NOTIONAL: ${fmt(notional)} below minNotional ${fmt(r.minNotional)}` };
  }
  if (!isZero(r.maxNotional) && cmp(notional, r.maxNotional) > 0)
    return { ok: false, reason: 'NOTIONAL: above maxNotional' };
  return { ok: true, price: fmt(p, stepDecimals(r.tickSize)), qty: fmt(q, stepDecimals(r.stepSize)) };
}

// A market unwind slice: quantity down to the market step. The notional check
// uses `refPrice` (the opposite touch) when the symbol applies it to market orders.
export function roundMarket(r: SymbolRules, qty: string, refPrice?: string): Rounded {
  if (r.status !== 'TRADING') return { ok: false, reason: `symbol status ${r.status}` };
  const q = roundToStep(dec(qty), r.marketStepSize, 'down');
  if (q.units <= 0n || cmp(q, r.marketMinQty) < 0) {
    return { ok: false, reason: 'MARKET_LOT_SIZE: quantity below minQty after rounding' };
  }
  if (!isZero(r.marketMaxQty) && cmp(q, r.marketMaxQty) > 0)
    return { ok: false, reason: 'MARKET_LOT_SIZE: above maxQty' };
  if (r.applyMinToMarket && refPrice !== undefined && !isZero(r.minNotional)) {
    if (cmp(mul(dec(refPrice), q), r.minNotional) < 0) return { ok: false, reason: 'NOTIONAL: below minNotional' };
  }
  return { ok: true, price: '0', qty: fmt(q, stepDecimals(r.marketStepSize)) };
}

// True when the price and quantity are already legal as given (used by tests and the mock venue).
export function isLegalQuote(r: SymbolRules, price: string, qty: string): boolean {
  const p = dec(price);
  const q = dec(qty);
  return (
    isMultiple(p, r.tickSize) &&
    isMultiple(q, r.stepSize) &&
    inBounds(p, r.minPrice, r.maxPrice) &&
    cmp(q, r.minQty) >= 0 &&
    (isZero(r.minNotional) || cmp(mul(p, q), r.minNotional) >= 0)
  );
}
