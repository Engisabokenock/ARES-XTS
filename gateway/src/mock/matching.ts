// Mock venue matching: resting orders with queue position on top of the mock
// exchange's book (market-data/mockSource.ts), with Binance's order semantics.
//
// Our orders are invisible in the public book (as on a real venue the stream
// would show them, but the mock book is generated independently). Queue model,
// the same as the C++ simulator's:
//   - a new order joins behind everything visible at its price (queue ahead = level size)
//   - a visible size decrease at that price is cancellation, spread proportionally:
//     ahead <- ahead * new / old (the level vanishing means nothing is ahead)
//   - an aggressive trade at our price consumes the queue ahead first, then fills
//     our orders in time priority
//   - a trade through our price, or the opposite side moving onto or through it,
//     fills the order completely at its own price
// LIMIT_MAKER orders that would take are rejected (-2010), as on Binance.
// Quantities are integers of 1e-8; prices are integers of the 0.01 tick.

import type { AggTrade, DepthUpdate } from '../types.ts';
import type { ExecutionReport } from '../orders/orderTracker.ts';
import type { MyTrade, OrderResponse } from '../orders/rest.ts';

export const QTY_UNIT = 1e8;
export const TICK = 0.01;
export const STEP_UNITS = 1_000; // LOT_SIZE stepSize 0.00001
export const MIN_QTY_UNITS = 1_000;
export const MIN_NOTIONAL = 5; // USDT

export class VenueError extends Error {
  constructor(
    readonly status: number,
    readonly code: number,
    msg: string,
    readonly data?: unknown,
  ) {
    super(msg);
  }
}

interface MockOrder {
  orderId: number;
  clientOrderId: string;
  side: 'BUY' | 'SELL';
  type: 'LIMIT_MAKER' | 'MARKET';
  ticks: number;
  qty: number; // units
  filled: number;
  quote: number; // cumulative quote, USDT
  ahead: number; // units of visible quantity ahead of us
  levelSeen: number; // visible level size when last observed, units
  status: 'NEW' | 'PARTIALLY_FILLED' | 'FILLED' | 'CANCELED' | 'EXPIRED';
  time: number;
  updateTime: number;
  locked: number; // units of the locked asset still reserved
}

export interface Book {
  bids: Map<number, number>; // ticks -> qty (BTC, float)
  asks: Map<number, number>;
}

export interface MatchingOptions {
  symbol: string;
  base: string;
  quote: string;
  book: Book;
  balances: Record<string, number>; // starting free balances, whole units
  makerFee: number;
  takerFee: number;
  now?: () => number;
  onEvent?: (ev: Record<string, unknown>) => void; // execution reports and account updates
  history?: number; // orders and trades kept for lookups (default HISTORY_ORDERS / HISTORY_TRADES)
}

// Order and trade history kept for lookups (GET /api/v3/order, myTrades). Bounded, so a
// days-long soak measures the gateway's memory, not the mock exchange's archive; the
// gateway only ever looks up recent orders.
export const HISTORY_ORDERS = 20_000;
export const HISTORY_TRADES = 20_000;

const fmtQty = (u: number): string => (u / QTY_UNIT).toFixed(8);
const fmtPx = (t: number): string => (t * TICK).toFixed(8);
const parseUnits = (s: string): number => Math.round(Number(s) * QTY_UNIT);
const lvl = (q: number | undefined): number => Math.round((q ?? 0) * QTY_UNIT);

export class MatchingEngine {
  private readonly orders = new Map<number, MockOrder>();
  private readonly byClient = new Map<string, number>(); // open orders only
  private readonly all = new Map<number, MockOrder>();
  private readonly trades: (MyTrade & { symbol: string })[] = [];
  private readonly free = new Map<string, number>(); // units
  private readonly locked = new Map<string, number>();
  private nextOrderId = 7_000_000;
  private nextTradeId = 90_000_000;
  private cancelSeq = 0;
  private readonly now: () => number;
  readonly stats = { placed: 0, rejected: 0, cancelled: 0, fills: 0, makerFills: 0, takerFills: 0 };

  constructor(private readonly o: MatchingOptions) {
    this.now = o.now ?? Date.now;
    for (const [a, v] of Object.entries(o.balances)) this.free.set(a, Math.round(v * QTY_UNIT));
  }

  // --- views -------------------------------------------------------------

  bestBid(): number {
    let b = -Infinity;
    for (const p of this.o.book.bids.keys()) if (p > b) b = p;
    return b;
  }

  bestAsk(): number {
    let a = Infinity;
    for (const p of this.o.book.asks.keys()) if (p < a) a = p;
    return a;
  }

  openOrders(): OrderResponse[] {
    return [...this.orders.values()].map((x) => this.doc(x));
  }

  balances(): { asset: string; free: string; locked: string }[] {
    const assets = new Set([...this.free.keys(), ...this.locked.keys()]);
    return [...assets].sort().map((a) => ({
      asset: a,
      free: fmtQty(this.free.get(a) ?? 0),
      locked: fmtQty(this.locked.get(a) ?? 0),
    }));
  }

  getOrder(by: { orderId?: number; origClientOrderId?: string }): OrderResponse {
    const x = this.find(by, true);
    if (!x) throw new VenueError(400, -2013, 'Order does not exist.');
    return this.doc(x);
  }

  myTrades(orderId: number): MyTrade[] {
    return this.trades
      .filter((t) => t.orderId === orderId)
      .map((t) => ({
        id: t.id,
        orderId: t.orderId,
        price: t.price,
        qty: t.qty,
        commission: t.commission,
        commissionAsset: t.commissionAsset,
        time: t.time,
        isBuyer: t.isBuyer,
        isMaker: t.isMaker,
      }));
  }

  orderCount(): number {
    return this.orders.size;
  }

  queueAhead(clientOrderId: string): number | undefined {
    const id = this.byClient.get(clientOrderId);
    return id === undefined ? undefined : this.orders.get(id)!.ahead / QTY_UNIT;
  }

  // --- requests ----------------------------------------------------------

  place(p: Record<string, string>): OrderResponse {
    if (p.symbol !== this.o.symbol) throw new VenueError(400, -1121, 'Invalid symbol.');
    const side = p.side as 'BUY' | 'SELL';
    if (side !== 'BUY' && side !== 'SELL') throw new VenueError(400, -1102, 'Mandatory parameter side was not sent.');
    const type = p.type;
    if (type !== 'LIMIT_MAKER' && type !== 'MARKET') throw new VenueError(400, -1116, 'Invalid orderType.');
    const qty = parseUnits(p.quantity ?? '0');
    if (!(qty > 0) || qty % STEP_UNITS !== 0) throw new VenueError(400, -1013, 'Filter failure: LOT_SIZE');
    if (qty < MIN_QTY_UNITS) throw new VenueError(400, -1013, 'Filter failure: LOT_SIZE');
    const cid = p.newClientOrderId ?? `mock-${this.nextOrderId}`;
    if (this.byClient.has(cid)) throw new VenueError(400, -2010, 'Duplicate order sent.');
    const t = this.now();
    if (type === 'MARKET') return this.market(cid, side, qty, t);

    const px = Number(p.price);
    const ticks = Math.round(px / TICK);
    if (!(ticks > 0) || Math.abs(ticks * TICK - px) > 1e-9)
      throw new VenueError(400, -1013, 'Filter failure: PRICE_FILTER');
    if ((ticks * TICK * qty) / QTY_UNIT < MIN_NOTIONAL) throw new VenueError(400, -1013, 'Filter failure: NOTIONAL');
    if ((side === 'BUY' && ticks >= this.bestAsk()) || (side === 'SELL' && ticks <= this.bestBid())) {
      this.stats.rejected += 1;
      throw new VenueError(400, -2010, 'Order would immediately match and take.');
    }
    const lockAsset = side === 'BUY' ? this.o.quote : this.o.base;
    const lockUnits = side === 'BUY' ? Math.ceil((ticks * qty) / 100) : qty;
    if ((this.free.get(lockAsset) ?? 0) < lockUnits) {
      this.stats.rejected += 1;
      throw new VenueError(400, -2010, 'Account has insufficient balance for requested action.');
    }
    this.move(lockAsset, -lockUnits, lockUnits);
    const level = lvl((side === 'BUY' ? this.o.book.bids : this.o.book.asks).get(ticks));
    const x: MockOrder = {
      orderId: this.nextOrderId++,
      clientOrderId: cid,
      side,
      type,
      ticks,
      qty,
      filled: 0,
      quote: 0,
      ahead: level,
      levelSeen: level,
      status: 'NEW',
      time: t,
      updateTime: t,
      locked: lockUnits,
    };
    this.orders.set(x.orderId, x);
    this.remember(x);
    this.byClient.set(cid, x.orderId);
    this.stats.placed += 1;
    this.report(x, 'NEW');
    this.account();
    return this.doc(x, t);
  }

  cancel(p: Record<string, string>): OrderResponse {
    if (p.symbol !== this.o.symbol) throw new VenueError(400, -1121, 'Invalid symbol.');
    const x = this.find({ orderId: p.orderId ? Number(p.orderId) : undefined, origClientOrderId: p.origClientOrderId });
    if (!x) throw new VenueError(400, -2011, 'Unknown order sent.');
    return this.cancelOrder(x, p.newClientOrderId ?? p.cancelNewClientOrderId);
  }

  cancelAll(symbol: string): OrderResponse[] {
    if (symbol !== this.o.symbol) throw new VenueError(400, -1121, 'Invalid symbol.');
    if (this.orders.size === 0) throw new VenueError(400, -2011, 'Unknown order sent.');
    return [...this.orders.values()].map((x) => this.cancelOrder(x));
  }

  cancelReplace(p: Record<string, string>): Record<string, unknown> {
    if (p.cancelReplaceMode !== 'STOP_ON_FAILURE' && p.cancelReplaceMode !== 'ALLOW_FAILURE') {
      throw new VenueError(400, -1102, 'Mandatory parameter cancelReplaceMode was not sent.');
    }
    if (p.type !== 'LIMIT_MAKER') throw new VenueError(400, -1116, 'Invalid orderType.');
    const x = this.find({
      orderId: p.cancelOrderId ? Number(p.cancelOrderId) : undefined,
      origClientOrderId: p.cancelOrigClientOrderId,
    });
    let cancelResponse: Record<string, unknown>;
    let cancelled = false;
    if (!x) cancelResponse = { code: -2011, msg: 'Unknown order sent.' };
    else {
      cancelResponse = this.cancelOrder(x, p.cancelNewClientOrderId) as unknown as Record<string, unknown>;
      cancelled = true;
    }
    if (!cancelled && p.cancelReplaceMode === 'STOP_ON_FAILURE') {
      throw new VenueError(400, -2022, 'Order cancel-replace failed.', {
        cancelResult: 'FAILURE',
        newOrderResult: 'NOT_ATTEMPTED',
        cancelResponse,
        newOrderResponse: null,
      });
    }
    try {
      const n = this.place({
        symbol: p.symbol!,
        side: p.side!,
        type: p.type,
        quantity: p.quantity!,
        price: p.price!,
        newClientOrderId: p.newClientOrderId!,
      });
      if (!cancelled) {
        throw new VenueError(409, -2021, 'Order cancel-replace partially failed.', {
          cancelResult: 'FAILURE',
          newOrderResult: 'SUCCESS',
          cancelResponse,
          newOrderResponse: n,
        });
      }
      return { cancelResult: 'SUCCESS', newOrderResult: 'SUCCESS', cancelResponse, newOrderResponse: n };
    } catch (e) {
      if (!(e instanceof VenueError) || e.code === -2021) throw e;
      throw new VenueError(409, -2021, 'Order cancel-replace partially failed.', {
        cancelResult: cancelled ? 'SUCCESS' : 'FAILURE',
        newOrderResult: 'FAILURE',
        cancelResponse,
        newOrderResponse: { code: e.code, msg: e.message },
      });
    }
  }

  // --- market events -----------------------------------------------------

  onDepth(ev: DepthUpdate): void {
    if (this.orders.size === 0) return;
    const changed = (levels: [string, string][], side: 'BUY' | 'SELL'): void => {
      for (const [p, q] of levels) {
        const ticks = Math.round(Number(p) / TICK);
        const now = lvl(Number(q));
        for (const x of this.orders.values()) {
          if (x.side !== side || x.ticks !== ticks) continue;
          if (now < x.levelSeen) x.ahead = x.levelSeen > 0 ? Math.floor((x.ahead * now) / x.levelSeen) : 0;
          x.levelSeen = now;
        }
      }
    };
    changed(ev.b, 'BUY');
    changed(ev.a, 'SELL');
    // The opposite side moved onto or through a resting order: an aggressor took it.
    const bid = this.bestBid();
    const ask = this.bestAsk();
    for (const x of [...this.orders.values()].sort((a, b) => a.orderId - b.orderId)) {
      if ((x.side === 'BUY' && ask <= x.ticks) || (x.side === 'SELL' && bid >= x.ticks))
        this.execute(x, x.qty - x.filled);
    }
  }

  onTrade(ev: AggTrade): void {
    if (this.orders.size === 0) return;
    const ticks = Math.round(Number(ev.p) / TICK);
    let left = parseUnits(ev.q);
    const hitsBids = ev.m; // buyer is maker: an aggressive sell
    const ours = [...this.orders.values()]
      .filter((x) => (hitsBids ? x.side === 'BUY' && x.ticks >= ticks : x.side === 'SELL' && x.ticks <= ticks))
      .sort((a, b) => (hitsBids ? b.ticks - a.ticks : a.ticks - b.ticks) || a.orderId - b.orderId);
    for (const x of ours) {
      if (x.ticks !== ticks) {
        this.execute(x, x.qty - x.filled); // traded through our price
        continue;
      }
      const eat = Math.min(x.ahead, left);
      x.ahead -= eat;
      left -= eat;
      if (left <= 0) break;
      const q = Math.min(left, x.qty - x.filled);
      left -= q;
      this.execute(x, q);
    }
  }

  // Drill helper: an aggressor takes `units` (default all) of an order, as if the market hit it.
  hit(clientOrderId: string, units?: number): void {
    const id = this.byClient.get(clientOrderId);
    if (id === undefined) throw new Error(`no open order ${clientOrderId}`);
    const x = this.orders.get(id)!;
    this.execute(x, Math.min(units ?? x.qty - x.filled, x.qty - x.filled));
  }

  // --- internals ---------------------------------------------------------

  private find(by: { orderId?: number; origClientOrderId?: string }, any = false): MockOrder | undefined {
    if (by.orderId !== undefined) {
      const x = (any ? this.all : this.orders).get(by.orderId);
      if (x && (!by.origClientOrderId || x.clientOrderId === by.origClientOrderId)) return x;
      return undefined;
    }
    if (by.origClientOrderId) {
      if (!any) {
        const id = this.byClient.get(by.origClientOrderId);
        return id === undefined ? undefined : this.orders.get(id);
      }
      let found: MockOrder | undefined;
      for (const x of this.all.values()) if (x.clientOrderId === by.origClientOrderId) found = x; // latest
      return found;
    }
    return undefined;
  }

  private move(asset: string, dFree: number, dLocked: number): void {
    this.free.set(asset, (this.free.get(asset) ?? 0) + dFree);
    this.locked.set(asset, (this.locked.get(asset) ?? 0) + dLocked);
  }

  private release(x: MockOrder): void {
    const asset = x.side === 'BUY' ? this.o.quote : this.o.base;
    this.move(asset, x.locked, -x.locked);
    x.locked = 0;
  }

  private close(x: MockOrder): void {
    this.orders.delete(x.orderId);
    this.byClient.delete(x.clientOrderId);
  }

  private cancelOrder(x: MockOrder, cancelId?: string): OrderResponse {
    const t = this.now();
    x.status = 'CANCELED';
    x.updateTime = t;
    this.release(x);
    this.close(x);
    this.stats.cancelled += 1;
    const c = cancelId ?? `cancel-${++this.cancelSeq}`;
    this.report(x, 'CANCELED', { c, C: x.clientOrderId });
    this.account();
    return { ...this.doc(x, t), clientOrderId: c, origClientOrderId: x.clientOrderId };
  }

  // A maker execution of `units` of a resting order at its own price.
  private execute(x: MockOrder, units: number): void {
    if (units <= 0 || !this.orders.has(x.orderId)) return;
    const t = this.now();
    const quote = (x.ticks * units) / 100; // quote units (1e-8 USDT)
    this.settle(x, units, quote, this.o.makerFee, true, t);
    x.filled += units;
    x.quote += quote / QTY_UNIT;
    x.updateTime = t;
    x.status = x.filled >= x.qty ? 'FILLED' : 'PARTIALLY_FILLED';
    const tr = this.trades[this.trades.length - 1]!;
    this.report(x, 'TRADE', { l: fmtQty(units), L: fmtPx(x.ticks), n: tr.commission, N: tr.commissionAsset, t: tr.id });
    if (x.status === 'FILLED') {
      this.release(x);
      this.close(x);
    }
    this.account();
  }

  // Moves balances for one execution and records the trade; commission in the asset received.
  private settle(x: MockOrder, units: number, quoteUnits: number, fee: number, maker: boolean, t: number): void {
    const q = Math.round(quoteUnits);
    if (x.side === 'BUY') {
      const spend = Math.min(q, x.locked);
      if (x.type === 'LIMIT_MAKER') {
        x.locked -= spend;
        this.move(this.o.quote, 0, -spend);
      } else this.move(this.o.quote, -q, 0);
      const fe = Math.floor(units * fee);
      this.move(this.o.base, units - fe, 0);
      this.record(x, units, x.ticks, fe, this.o.base, true, maker, t);
    } else {
      if (x.type === 'LIMIT_MAKER') {
        x.locked -= units;
        this.move(this.o.base, 0, -units);
      } else this.move(this.o.base, -units, 0);
      const fe = Math.floor(q * fee);
      this.move(this.o.quote, q - fe, 0);
      this.record(x, units, x.ticks, fe, this.o.quote, false, maker, t);
    }
  }

  // Keeps an order for lookups; the oldest closed orders go once the history is full.
  private remember(x: MockOrder): void {
    this.all.set(x.orderId, x);
    const cap = this.o.history ?? HISTORY_ORDERS;
    if (this.all.size <= cap) return;
    for (const [id, o] of this.all) {
      if (this.all.size <= cap * 0.9) break;
      if (!this.orders.has(id) && o !== x) this.all.delete(id);
    }
  }

  private record(
    x: MockOrder,
    units: number,
    ticks: number,
    fee: number,
    asset: string,
    buyer: boolean,
    maker: boolean,
    t: number,
  ): void {
    this.trades.push({
      symbol: this.o.symbol,
      id: this.nextTradeId++,
      orderId: x.orderId,
      price: fmtPx(ticks),
      qty: fmtQty(units),
      commission: fmtQty(fee),
      commissionAsset: asset,
      time: t,
      isBuyer: buyer,
      isMaker: maker,
    });
    const cap = this.o.history ?? HISTORY_TRADES;
    if (this.trades.length > cap) this.trades.splice(0, this.trades.length - Math.floor(cap * 0.9));
    this.stats.fills += 1;
    if (maker) this.stats.makerFills += 1;
    else this.stats.takerFills += 1;
  }

  // A MARKET order walks the visible book (the mock book itself is not depleted).
  private market(cid: string, side: 'BUY' | 'SELL', qty: number, t: number): OrderResponse {
    const levels = [...(side === 'BUY' ? this.o.book.asks : this.o.book.bids).entries()].sort((a, b) =>
      side === 'BUY' ? a[0] - b[0] : b[0] - a[0],
    );
    const x: MockOrder = {
      orderId: this.nextOrderId++,
      clientOrderId: cid,
      side,
      type: 'MARKET',
      ticks: 0,
      qty,
      filled: 0,
      quote: 0,
      ahead: 0,
      levelSeen: 0,
      status: 'NEW',
      time: t,
      updateTime: t,
      locked: 0,
    };
    // Balance check against the whole order at the worst level it would reach.
    let need = 0;
    let rest = qty;
    for (const [p, q] of levels) {
      const take = Math.min(rest, lvl(q));
      need += (p * take) / 100;
      rest -= take;
      if (rest <= 0) break;
    }
    const enough =
      side === 'BUY' ? (this.free.get(this.o.quote) ?? 0) >= Math.ceil(need) : (this.free.get(this.o.base) ?? 0) >= qty;
    if (!enough) throw new VenueError(400, -2010, 'Account has insufficient balance for requested action.');
    this.remember(x);
    this.report(x, 'NEW');
    const fills: NonNullable<OrderResponse['fills']> = [];
    rest = qty;
    for (const [p, q] of levels) {
      if (rest <= 0) break;
      const take = Math.min(rest, lvl(q));
      if (take <= 0) continue;
      x.ticks = p;
      this.settle(x, take, (p * take) / 100, this.o.takerFee, false, t);
      x.filled += take;
      x.quote += (p * take) / 100 / QTY_UNIT;
      rest -= take;
      x.status = x.filled >= x.qty ? 'FILLED' : 'PARTIALLY_FILLED';
      const tr = this.trades[this.trades.length - 1]!;
      fills.push({
        price: tr.price,
        qty: tr.qty,
        commission: tr.commission,
        commissionAsset: tr.commissionAsset,
        tradeId: tr.id,
      });
      this.report(x, 'TRADE', { l: fmtQty(take), L: fmtPx(p), n: tr.commission, N: tr.commissionAsset, t: tr.id });
    }
    if (x.filled < x.qty) {
      x.status = 'EXPIRED';
      this.report(x, 'EXPIRED');
    }
    this.account();
    return { ...this.doc(x, t), fills };
  }

  private doc(x: MockOrder, transactTime?: number): OrderResponse {
    return {
      symbol: this.o.symbol,
      orderId: x.orderId,
      clientOrderId: x.clientOrderId,
      price: x.type === 'MARKET' ? '0.00000000' : fmtPx(x.ticks),
      origQty: fmtQty(x.qty),
      executedQty: fmtQty(x.filled),
      cummulativeQuoteQty: x.quote.toFixed(8),
      status: x.status,
      type: x.type,
      side: x.side,
      ...(transactTime !== undefined ? { transactTime } : { time: x.time }),
    };
  }

  private report(x: MockOrder, exec: string, extra: Partial<ExecutionReport> = {}): void {
    const t = this.now();
    const er: ExecutionReport = {
      e: 'executionReport',
      E: t,
      s: this.o.symbol,
      c: x.clientOrderId,
      C: '',
      S: x.side,
      o: x.type,
      q: fmtQty(x.qty),
      p: x.type === 'MARKET' ? '0.00000000' : fmtPx(x.ticks),
      x: exec,
      X: x.status,
      r: 'NONE',
      i: x.orderId,
      l: '0.00000000',
      z: fmtQty(x.filled),
      L: '0.00000000',
      n: '0',
      N: null,
      T: t,
      t: -1,
      ...extra,
    };
    this.o.onEvent?.(er as unknown as Record<string, unknown>);
  }

  private account(): void {
    const t = this.now();
    this.o.onEvent?.({
      e: 'outboundAccountPosition',
      E: t,
      u: t,
      B: [this.o.base, this.o.quote].map((a) => ({
        a,
        f: fmtQty(this.free.get(a) ?? 0),
        l: fmtQty(this.locked.get(a) ?? 0),
      })),
    });
  }
}
