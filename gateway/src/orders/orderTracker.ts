// The gateway's book of its own orders, and the single place wire messages
// about orders are produced.
//
// Exchange information arrives from three sources that can overlap or come
// in any order: REST responses, the user-data stream, and lookups made while
// reconciling. The tracker makes the engine see each fact once:
//   - order_ack once per clientId (a fill that arrives first is preceded by its ack)
//   - order_reject once, only for an order that never rested
//   - every fill once, keyed by the exchange trade id; quantities signed (SELL < 0)
//   - cancel_ack once per order that ended without filling completely
// An order is terminal when filled, cancelled, expired or rejected; terminal
// orders are remembered for a while so late duplicates are recognised.

import { add, cmp, dec, type Dec, fmt, isZero, ZERO } from './decimal.ts';
import type { OrderResponse, MyTrade } from './rest.ts';
import type { OrderStatus, WireMessage } from '../protocol.ts';

export type Side = 'BUY' | 'SELL';
export type OrderKind = 'quote' | 'market';

export interface TrackedOrder {
  clientId: string;
  kind: OrderKind;
  side: Side;
  price: string; // '0' for market orders
  qty: string;
  exchangeId: number | null;
  filled: Dec;
  status: 'pending' | 'open' | 'filled' | 'canceled' | 'expired' | 'rejected';
  acked: boolean;
  closedAt: number | null;
  tradeIds: Set<number>;
  adopted: boolean; // found open on the exchange and kept by the engine, not placed in this session
}

// Fields of an executionReport we use (Binance user-data stream).
export interface ExecutionReport {
  e: 'executionReport';
  E: number;
  s: string;
  c: string; // client order id (for a cancel: the cancel request's id)
  C: string; // original client order id (set on cancels)
  S: Side;
  o: string; // order type
  q: string;
  p: string;
  x: string; // execution type: NEW, CANCELED, REPLACED, REJECTED, TRADE, EXPIRED, TRADE_PREVENTION
  X: string; // order status
  r: string; // reject reason
  i: number; // order id
  l: string; // last executed quantity
  z: string; // cumulative filled quantity
  L: string; // last executed price
  n: string; // commission
  N: string | null; // commission asset
  T: number; // transaction time
  t: number; // trade id (-1 when not a trade)
}

const STATUS_MAP: Record<string, OrderStatus> = {
  NEW: 'NEW',
  PENDING_NEW: 'NEW',
  PARTIALLY_FILLED: 'PARTIALLY_FILLED',
  FILLED: 'FILLED',
  CANCELED: 'CANCELED',
  PENDING_CANCEL: 'NEW',
  EXPIRED: 'EXPIRED',
  EXPIRED_IN_MATCH: 'EXPIRED',
  REJECTED: 'REJECTED',
};

export interface TrackerOptions {
  symbol: string;
  quoteAsset: string;
  emit: (msg: WireMessage) => void;
  now?: () => number;
  retainMs?: number; // how long terminal orders are remembered (default 1 h)
  log?: (msg: string) => void;
}

export class OrderTracker {
  private readonly orders = new Map<string, TrackedOrder>();
  private readonly byExchangeId = new Map<number, string>();
  private readonly now: () => number;
  readonly stats = { acks: 0, rejects: 0, fills: 0, cancels: 0, duplicateFills: 0, foreignEvents: 0 };

  constructor(private readonly o: TrackerOptions) {
    this.now = o.now ?? Date.now;
  }

  get(clientId: string): TrackedOrder | undefined {
    return this.orders.get(clientId);
  }

  byOrderId(id: number): TrackedOrder | undefined {
    const c = this.byExchangeId.get(id);
    return c === undefined ? undefined : this.orders.get(c);
  }

  // Orders that may still be resting (or whose fate is not yet known).
  live(): TrackedOrder[] {
    return [...this.orders.values()].filter((x) => x.closedAt === null);
  }

  all(): TrackedOrder[] {
    return [...this.orders.values()];
  }

  isTerminal(o: TrackedOrder): boolean {
    return o.closedAt !== null;
  }

  register(clientId: string, kind: OrderKind, side: Side, price: string, qty: string, adopted = false): TrackedOrder {
    if (this.orders.has(clientId)) throw new Error(`clientId ${clientId} already used`);
    const t: TrackedOrder = {
      clientId,
      kind,
      side,
      price,
      qty,
      exchangeId: null,
      filled: ZERO,
      status: 'pending',
      acked: false,
      closedAt: null,
      tradeIds: new Set(),
      adopted,
    };
    this.orders.set(clientId, t);
    this.prune();
    return t;
  }

  private stamp(): Pick<WireMessage, 'v' | 'ts' | 'rts' | 'lat'> {
    const t = this.now();
    return { v: 1, ts: t, rts: t, lat: [] };
  }

  private setExchangeId(o: TrackedOrder, id: number | null | undefined): void {
    if (id === null || id === undefined || id < 0 || o.exchangeId !== null) return;
    o.exchangeId = id;
    this.byExchangeId.set(id, o.clientId);
  }

  private close(o: TrackedOrder, status: TrackedOrder['status']): void {
    if (o.closedAt !== null) return;
    o.status = status;
    o.closedAt = this.now();
  }

  ack(clientId: string, exchangeId: number, status: string, ts?: number): void {
    const o = this.orders.get(clientId);
    if (!o) return;
    this.setExchangeId(o, exchangeId);
    if (o.status === 'pending') o.status = 'open';
    if (o.acked || o.status === 'rejected') return;
    o.acked = true;
    this.stats.acks += 1;
    this.o.emit({
      ...this.stamp(),
      ...(ts ? { ts } : {}),
      type: 'order_ack',
      clientId,
      exchangeId: String(exchangeId),
      status: STATUS_MAP[status] ?? 'NEW',
    });
  }

  // The order never rested (refused locally, or rejected by the exchange).
  reject(clientId: string, reason: string): void {
    const o = this.orders.get(clientId);
    if (!o || o.acked || o.closedAt !== null) return;
    this.close(o, 'rejected');
    this.stats.rejects += 1;
    this.o.emit({ ...this.stamp(), type: 'order_reject', clientId, reason: reason.slice(0, 200) });
  }

  // One execution. `final` comes from the exchange's order status when known;
  // otherwise it is inferred from the cumulative quantity.
  fill(
    clientId: string,
    tradeId: number,
    qty: string,
    price: string,
    fee: string,
    feeAsset: string | null,
    exchangeId?: number,
    final?: boolean,
    ts?: number,
  ): boolean {
    const o = this.orders.get(clientId);
    if (!o) return false;
    if (o.tradeIds.has(tradeId)) {
      this.stats.duplicateFills += 1;
      return false;
    }
    const q = dec(qty);
    if (isZero(q)) return false;
    this.setExchangeId(o, exchangeId);
    if (!o.acked && o.exchangeId !== null) this.ack(clientId, o.exchangeId, 'NEW');
    o.tradeIds.add(tradeId);
    o.filled = add(o.filled, q);
    const done = final ?? cmp(o.filled, dec(o.qty)) >= 0;
    if (o.status === 'pending' || o.status === 'rejected') o.status = 'open';
    if (done) this.close(o, 'filled');
    this.stats.fills += 1;
    const signed = o.side === 'BUY' ? fmt(q) : `-${fmt(q)}`;
    this.o.emit({
      ...this.stamp(),
      ...(ts ? { ts } : {}),
      type: 'fill',
      clientId,
      qty: signed,
      price: fmt(dec(price)),
      fee: fmt(dec(fee)),
      feeAsset: feeAsset || this.o.quoteAsset,
      final: done,
    });
    return true;
  }

  // The order left the book without filling completely (cancelled or expired).
  canceled(clientId: string, reason: string, expired = false, exchangeId?: number): void {
    const o = this.orders.get(clientId);
    if (!o) return;
    this.setExchangeId(o, exchangeId);
    if (o.closedAt !== null) return;
    if (!o.acked && o.exchangeId !== null) this.ack(clientId, o.exchangeId, 'NEW');
    this.close(o, expired ? 'expired' : 'canceled');
    this.stats.cancels += 1;
    this.o.emit({ ...this.stamp(), type: 'cancel_ack', clientId, reason });
  }

  // Answer a cancel for an order that is already closed or was never seen, so every cancel gets a reply.
  cancelAnswer(clientId: string, reason: string): void {
    this.o.emit({ ...this.stamp(), type: 'cancel_ack', clientId, reason });
  }

  // --- applying exchange documents --------------------------------------

  clientIdFor(er: Pick<ExecutionReport, 'i' | 'c' | 'C' | 'x'>): string | undefined {
    const byId = this.byExchangeId.get(er.i);
    if (byId) return byId;
    if (er.C && this.orders.has(er.C)) return er.C;
    if (this.orders.has(er.c)) return er.c;
    return undefined;
  }

  // A user-data executionReport. Returns false for orders this gateway does not know.
  applyExecutionReport(er: ExecutionReport): boolean {
    if (er.s !== this.o.symbol) return false;
    const cid = this.clientIdFor(er);
    if (!cid) {
      this.stats.foreignEvents += 1;
      return false;
    }
    switch (er.x) {
      case 'NEW':
        this.ack(cid, er.i, er.X, er.E);
        break;
      case 'TRADE':
        this.fill(cid, er.t, er.l, er.L, er.n, er.N, er.i, er.X === 'FILLED', er.E);
        break;
      case 'CANCELED':
        this.canceled(cid, 'canceled', false, er.i);
        break;
      case 'EXPIRED':
      case 'TRADE_PREVENTION':
        if (er.X === 'FILLED') break;
        this.canceled(cid, `expired: ${er.x}`, true, er.i);
        break;
      case 'REJECTED':
        this.reject(cid, er.r || 'rejected');
        break;
      default:
        break;
    }
    return true;
  }

  // An order document (REST response or lookup). Fills are not inferred from it:
  // trades come only with their trade ids (user data, myTrades, FULL responses).
  applyOrder(r: OrderResponse, clientId?: string): void {
    const cid = clientId ?? this.clientIdFor({ i: r.orderId, c: r.clientOrderId, C: r.origClientOrderId ?? '', x: '' });
    if (!cid) return;
    const o = this.orders.get(cid)!;
    this.setExchangeId(o, r.orderId);
    for (const f of r.fills ?? []) {
      this.fill(cid, f.tradeId, f.qty, f.price, f.commission, f.commissionAsset, r.orderId);
    }
    const st = r.status;
    if (st === 'REJECTED') this.reject(cid, 'rejected');
    else this.ack(cid, r.orderId, st);
    if (st === 'CANCELED' || st === 'EXPIRED' || st === 'EXPIRED_IN_MATCH') {
      // Only close once every execution is accounted for; otherwise the caller recovers trades first.
      if (cmp(o.filled, dec(r.executedQty)) >= 0)
        this.canceled(cid, st === 'CANCELED' ? 'canceled' : `expired: ${st}`, st !== 'CANCELED');
    }
  }

  // Trades from GET /api/v3/myTrades for one order: missing ones are emitted, known ones skipped.
  applyTrades(clientId: string, trades: MyTrade[], orderStatus?: string): number {
    let n = 0;
    const sorted = [...trades].sort((a, b) => a.id - b.id);
    for (const t of sorted) {
      if (this.fill(clientId, t.id, t.qty, t.price, t.commission, t.commissionAsset, t.orderId, undefined, t.time)) n++;
    }
    const o = this.orders.get(clientId);
    if (o && orderStatus === 'FILLED' && o.closedAt === null) this.close(o, 'filled');
    return n;
  }

  // Forget terminal orders older than the retention window.
  private prune(): void {
    const keep = this.o.retainMs ?? 3_600_000;
    if (this.orders.size < 2_000) return;
    const t = this.now();
    for (const [cid, o] of this.orders) {
      if (o.closedAt !== null && t - o.closedAt > keep) {
        this.orders.delete(cid);
        if (o.exchangeId !== null) this.byExchangeId.delete(o.exchangeId);
      }
    }
  }
}
