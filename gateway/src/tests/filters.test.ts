// Tick and lot rounding: exact decimals, always in the passive direction.

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { cmp, dec, fmt, isMultiple, mul, roundToStep, sub } from '../orders/decimal.ts';
import { isLegalQuote, parseSymbolRules, roundMarket, roundQuote, type RawSymbol } from '../orders/filters.ts';
import { prng } from '../market-data/mockSource.ts';

const RAW: RawSymbol = {
  symbol: 'BTCUSDT',
  status: 'TRADING',
  baseAsset: 'BTC',
  quoteAsset: 'USDT',
  orderTypes: ['LIMIT', 'LIMIT_MAKER', 'MARKET'],
  cancelReplaceAllowed: true,
  filters: [
    { filterType: 'PRICE_FILTER', minPrice: '0.01000000', maxPrice: '1000000.00000000', tickSize: '0.01000000' },
    { filterType: 'LOT_SIZE', minQty: '0.00001000', maxQty: '9000.00000000', stepSize: '0.00001000' },
    { filterType: 'MARKET_LOT_SIZE', minQty: '0.00000000', maxQty: '100.00000000', stepSize: '0.00000000' },
    { filterType: 'NOTIONAL', minNotional: '5.00000000', applyMinToMarket: true, maxNotional: '9000000.00000000' },
  ],
};
const R = parseSymbolRules(RAW);

test('decimals are exact where floats are not', () => {
  assert.equal(0.1 + 0.2 === 0.3, false);
  assert.equal(fmt({ ...dec('0.1'), units: dec('0.1').units + dec('0.2').units }), '0.3');
  assert.equal(fmt(dec('67000.01000000')), '67000.01');
  assert.equal(fmt(dec('-0.00005000')), '-0.00005');
  assert.equal(fmt(dec('0')), '0');
  assert.equal(fmt(dec('5'), 2), '5.00');
  assert.equal(fmt(mul(dec('67000.01'), dec('0.0001'))), '6.700001');
  assert.equal(fmt(sub(dec('1'), dec('0.00000001'))), '0.99999999');
  assert.throws(() => dec('1e-8'));
  assert.throws(() => dec('abc'));
});

test('rounding to a step: down, up, and negative values', () => {
  const t = dec('0.01');
  assert.equal(fmt(roundToStep(dec('67000.019'), t, 'down')), '67000.01');
  assert.equal(fmt(roundToStep(dec('67000.011'), t, 'up')), '67000.02');
  assert.equal(fmt(roundToStep(dec('67000.01'), t, 'up')), '67000.01'); // already on tick: unchanged
  assert.equal(fmt(roundToStep(dec('-0.015'), t, 'down')), '-0.02');
  assert.equal(fmt(roundToStep(dec('-0.015'), t, 'up')), '-0.01');
  assert.equal(fmt(roundToStep(dec('7.3'), dec('0.5'), 'down')), '7');
});

test('a BUY rounds down, a SELL rounds up, the quantity rounds down', () => {
  assert.deepEqual(roundQuote(R, 'BUY', '67000.019', '0.000159'), { ok: true, price: '67000.01', qty: '0.00015' });
  assert.deepEqual(roundQuote(R, 'SELL', '67000.011', '0.000159'), { ok: true, price: '67000.02', qty: '0.00015' });
  assert.deepEqual(roundQuote(R, 'BUY', '67000', '0.0001'), { ok: true, price: '67000.00', qty: '0.00010' });
});

test('orders illegal after rounding are refused with the rule they break', () => {
  const r1 = roundQuote(R, 'BUY', '67000', '0.000071'); // 0.00007 * 67000 = 4.69 < 5
  assert.equal(r1.ok, false);
  assert.match(!r1.ok ? r1.reason : '', /NOTIONAL/);
  const r2 = roundQuote(R, 'BUY', '67000', '0.000009'); // rounds to 0
  assert.match(!r2.ok ? r2.reason : '', /LOT_SIZE/);
  const r3 = roundQuote(R, 'SELL', '2000000', '1');
  assert.match(!r3.ok ? r3.reason : '', /PRICE_FILTER/);
  const r4 = roundQuote(R, 'BUY', '0.004', '1');
  assert.equal(r4.ok, false);
  const halted = parseSymbolRules({ ...RAW, status: 'HALT' });
  assert.match((roundQuote(halted, 'BUY', '67000', '1') as { reason: string }).reason, /HALT/);
  const noMaker = parseSymbolRules({ ...RAW, orderTypes: ['LIMIT'] });
  assert.match((roundQuote(noMaker, 'BUY', '67000', '1') as { reason: string }).reason, /LIMIT_MAKER/);
});

test('market orders: a zero MARKET_LOT_SIZE step means the LOT_SIZE step', () => {
  assert.equal(fmt(R.marketStepSize), '0.00001');
  assert.deepEqual(roundMarket(R, '0.0012345'), { ok: true, price: '0', qty: '0.00123' });
  assert.equal(roundMarket(R, '0.00005', '67000').ok, false); // 3.35 USDT < 5, applied to market orders
  assert.equal(roundMarket(R, '0.00005').ok, true); // no reference price: the exchange checks
});

test('property: every rounded quote is legal, passive, and within one tick and one step', () => {
  const rnd = prng(42);
  const tick = R.tickSize;
  const step = R.stepSize;
  for (let i = 0; i < 5_000; i++) {
    const side = rnd() < 0.5 ? 'BUY' : 'SELL';
    const price = (10_000 + rnd() * 90_000).toFixed(1 + Math.floor(rnd() * 7));
    const qty = (0.0001 + rnd() * 0.5).toFixed(1 + Math.floor(rnd() * 8));
    const r = roundQuote(R, side, price, qty);
    if (!r.ok) {
      assert.match(r.reason, /NOTIONAL|LOT_SIZE/);
      continue;
    }
    const p = dec(r.price);
    const q = dec(r.qty);
    assert.ok(isMultiple(p, tick) && isMultiple(q, step), `${price} ${qty} -> ${r.price} ${r.qty}`);
    assert.ok(isLegalQuote(R, r.price, r.qty));
    const dp = sub(p, dec(price));
    if (side === 'BUY') assert.ok(cmp(dp, dec('0')) <= 0 && cmp(dp, dec('-0.01')) > 0);
    else assert.ok(cmp(dp, dec('0')) >= 0 && cmp(dp, tick) < 0);
    const dq = sub(dec(qty), q);
    assert.ok(cmp(dq, dec('0')) >= 0 && cmp(dq, step) < 0);
  }
});
