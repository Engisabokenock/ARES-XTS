// Turns engine orders (protocol v1) into Binance requests.
//
//   place      -> POST /api/v3/order, type LIMIT_MAKER (post-only: rejected rather than taking)
//   replace    -> POST /api/v3/order/cancelReplace, STOP_ON_FAILURE (no new order unless the old
//                 one was cancelled), orderRateLimitExceededMode CANCEL_ONLY (the old quote is
//                 still pulled when the order limit is reached)
//   cancel     -> DELETE /api/v3/order
//   cancel_all -> DELETE /api/v3/openOrders (every open order on the symbol, ours or not)
//   market     -> POST /api/v3/order, type MARKET (unwind slices only)
//
// Rules:
//   - prices and quantities are rounded to the symbol's tick and lot before sending
//     (passive direction); an order illegal after rounding is refused locally
//   - a cancel or replace for an order whose place is still in flight waits for it
//   - a cancel_all also catches places still in flight: they are cancelled as soon as they rest
//   - a request with an unknown outcome (timeout, lost connection, 5xx) is never treated as
//     rejected: the order is looked up by clientId until its state is known
//   - every engine order gets an answer (order_ack/order_reject, cancel_ack, fills)

import { cmp, dec } from './decimal.ts';
import { roundMarket, roundQuote, type SymbolRules } from './filters.ts';
import type { OrderTracker } from './orderTracker.ts';
import { BinanceError, ERR, type OrderResponse, type BinanceRest, UnknownOutcome } from './rest.ts';
import type { EngineOrder } from '../engineLink.ts';

export interface ExecutorOptions {
  symbol: string;
  rest: BinanceRest;
  rules: SymbolRules;
  tracker: OrderTracker;
  onReconcileAck?: (keep: string[]) => void;
  lookupRetryMs?: number;
  log?: (msg: string) => void;
}

export class QuoteExecutor {
  private readonly inflight = new Map<string, Promise<void>>(); // clientId -> place/replace in flight
  private cancelEpoch = 0; // bumped by cancel_all: places sent before it are cancelled when they rest
  private readonly placedEpoch = new Map<string, number>();
  private readonly resolving = new Map<string, Promise<void>>();
  readonly stats = {
    places: 0,
    replaces: 0,
    cancels: 0,
    cancelAlls: 0,
    markets: 0,
    localRejects: 0,
    unknownOutcomes: 0,
  };

  constructor(private readonly o: ExecutorOptions) {}

  private log(m: string): void {
    this.o.log?.(m);
  }

  get tracker(): OrderTracker {
    return this.o.tracker;
  }

  // Waits for every request in flight (used by tests, scripts and shutdown).
  async idle(): Promise<void> {
    while (this.inflight.size || this.resolving.size) {
      await Promise.allSettled([...this.inflight.values(), ...this.resolving.values()]);
    }
  }

  handle(msg: EngineOrder): Promise<void> {
    switch (msg.type) {
      case 'place':
        return this.track(msg.clientId, this.place(msg.clientId, msg.side, msg.price, msg.qty));
      case 'replace':
        return this.track(msg.clientId, this.replace(msg));
      case 'cancel':
        return this.cancel(msg.clientId);
      case 'cancel_all':
        return this.cancelAll('engine cancel_all');
      case 'market':
        return this.track(msg.clientId, this.market(msg.clientId, msg.side, msg.qty));
      case 'reconcile_ack':
        this.o.onReconcileAck?.(msg.keep);
        return Promise.resolve();
    }
  }

  private track(clientId: string, p: Promise<void>): Promise<void> {
    const wrapped = p
      .catch((e) => this.log(`order ${clientId}: ${String(e)}`))
      .finally(() => this.inflight.delete(clientId));
    this.inflight.set(clientId, wrapped);
    return wrapped;
  }

  private async place(clientId: string, side: 'BUY' | 'SELL', price: string, qty: string): Promise<void> {
    const t = this.o.tracker;
    this.stats.places += 1;
    const r = roundQuote(this.o.rules, side, price, qty);
    t.register(clientId, 'quote', side, r.ok ? r.price : price, r.ok ? r.qty : qty);
    if (!r.ok) {
      this.stats.localRejects += 1;
      t.reject(clientId, `refused locally: ${r.reason}`);
      return;
    }
    this.placedEpoch.set(clientId, this.cancelEpoch);
    try {
      const res = await this.o.rest.newOrder({
        symbol: this.o.symbol,
        side,
        type: 'LIMIT_MAKER',
        quantity: r.qty,
        price: r.price,
        newClientOrderId: clientId,
        newOrderRespType: 'RESULT',
      });
      t.applyOrder(res, clientId);
    } catch (e) {
      if (e instanceof BinanceError) {
        t.reject(clientId, e.msg);
        this.placedEpoch.delete(clientId); // never rested: nothing to cancel later (and no leak)
        return;
      }
      if (e instanceof UnknownOutcome) {
        this.stats.unknownOutcomes += 1;
        await this.resolve(clientId);
      } else throw e;
    }
    await this.afterRest(clientId);
  }

  // A cancel_all that came while this place was in flight: cancel it now that it rests.
  private async afterRest(clientId: string): Promise<void> {
    const ep = this.placedEpoch.get(clientId);
    this.placedEpoch.delete(clientId);
    const o = this.o.tracker.get(clientId);
    if (ep !== undefined && ep !== this.cancelEpoch && o && !this.o.tracker.isTerminal(o)) {
      await this.cancelNow(clientId);
    }
  }

  private async replace(msg: Extract<EngineOrder, { type: 'replace' }>): Promise<void> {
    const t = this.o.tracker;
    this.stats.replaces += 1;
    const pending = this.inflight.get(msg.cancelClientId);
    if (pending) await pending;
    let old = t.get(msg.cancelClientId);
    if (old && !t.isTerminal(old) && old.exchangeId === null) {
      await this.resolve(old.clientId); // state unknown (timed-out place): learn it first
      old = t.get(msg.cancelClientId);
    }
    // Nothing resting to replace (gone, or never known): this is a plain place.
    if (!old || t.isTerminal(old)) return this.place(msg.clientId, msg.side, msg.price, msg.qty);
    const r = roundQuote(this.o.rules, msg.side, msg.price, msg.qty);
    t.register(msg.clientId, 'quote', msg.side, r.ok ? r.price : msg.price, r.ok ? r.qty : msg.qty);
    if (!r.ok) {
      this.stats.localRejects += 1;
      t.reject(msg.clientId, `refused locally: ${r.reason}`);
      return;
    }
    this.placedEpoch.set(msg.clientId, this.cancelEpoch);
    try {
      const res = await this.o.rest.cancelReplace({
        symbol: this.o.symbol,
        side: msg.side,
        type: 'LIMIT_MAKER',
        cancelReplaceMode: 'STOP_ON_FAILURE',
        cancelOrigClientOrderId: msg.cancelClientId,
        newClientOrderId: msg.clientId,
        quantity: r.qty,
        price: r.price,
        newOrderRespType: 'RESULT',
        orderRateLimitExceededMode: 'CANCEL_ONLY',
      });
      await this.applyCancelReplace(msg.cancelClientId, msg.clientId, res);
    } catch (e) {
      if (e instanceof BinanceError) {
        const data = e.data as Parameters<QuoteExecutor['applyCancelReplace']>[2] | undefined;
        if (data && typeof data === 'object' && 'cancelResult' in data) {
          await this.applyCancelReplace(msg.cancelClientId, msg.clientId, data, e.msg);
        } else {
          t.reject(msg.clientId, e.msg); // refused before anything happened (old order untouched)
        }
      } else if (e instanceof UnknownOutcome) {
        this.stats.unknownOutcomes += 1;
        await Promise.all([this.resolve(msg.cancelClientId), this.resolve(msg.clientId)]);
      } else throw e;
    }
    await this.afterRest(msg.clientId);
  }

  private async applyCancelReplace(
    oldId: string,
    newId: string,
    res: {
      cancelResult: string;
      newOrderResult: string;
      cancelResponse: unknown;
      newOrderResponse: unknown;
    },
    errMsg = '',
  ): Promise<void> {
    const t = this.o.tracker;
    const isOrder = (x: unknown): x is OrderResponse => typeof x === 'object' && x !== null && 'orderId' in x;
    const reason = (x: unknown): string =>
      typeof x === 'object' && x !== null && 'msg' in x ? String((x as { msg: unknown }).msg) : errMsg;
    if (res.cancelResult === 'SUCCESS' && isOrder(res.cancelResponse)) {
      const c = res.cancelResponse;
      const old = t.get(oldId);
      if (old && cmp(old.filled, dec(c.executedQty)) < 0)
        await this.resolve(oldId); // fills we have not seen
      else t.canceled(oldId, 'replaced', false, c.orderId);
    } else if (res.cancelResult === 'FAILURE') {
      await this.resolve(oldId); // most likely filled meanwhile: learn the truth
    }
    if (res.newOrderResult === 'SUCCESS' && isOrder(res.newOrderResponse)) t.applyOrder(res.newOrderResponse, newId);
    else
      t.reject(
        newId,
        `replace: new order ${res.newOrderResult}: ${reason(res.newOrderResponse) || reason(res.cancelResponse)}`,
      );
  }

  private async cancel(clientId: string): Promise<void> {
    const pending = this.inflight.get(clientId);
    if (pending) await pending;
    const o = this.o.tracker.get(clientId);
    if (!o) {
      this.o.tracker.cancelAnswer(clientId, 'unknown order');
      return;
    }
    if (this.o.tracker.isTerminal(o)) {
      this.o.tracker.cancelAnswer(clientId, `already closed: ${o.status}`);
      return;
    }
    await this.cancelNow(clientId);
  }

  private async cancelNow(clientId: string): Promise<void> {
    const t = this.o.tracker;
    this.stats.cancels += 1;
    try {
      const res = await this.o.rest.cancelOrder({ symbol: this.o.symbol, origClientOrderId: clientId });
      const o = t.get(clientId);
      if (o && cmp(o.filled, dec(res.executedQty)) < 0) await this.resolve(clientId);
      else t.canceled(clientId, 'canceled', false, res.orderId);
    } catch (e) {
      if (e instanceof BinanceError && e.code !== ERR.CANCEL_REJECTED && e.code !== ERR.NO_SUCH_ORDER) {
        // e.g. rate limited: the order is still resting; let the engine retry, but say so.
        this.log(`cancel ${clientId}: ${e.message}`);
      }
      await this.resolve(clientId);
      const o = t.get(clientId);
      if (o && !t.isTerminal(o) && e instanceof BinanceError) {
        t.cancelAnswer(clientId, `cancel failed, still open: ${e.msg}`);
      }
    }
  }

  async cancelAll(reason: string): Promise<void> {
    const t = this.o.tracker;
    this.stats.cancelAlls += 1;
    this.cancelEpoch += 1;
    let cancelled: OrderResponse[] = [];
    try {
      cancelled = await this.o.rest.cancelOpenOrders(this.o.symbol);
    } catch (e) {
      // -2011 here means there was nothing open; anything else is a real failure.
      if (!(e instanceof BinanceError && e.code === ERR.CANCEL_REJECTED)) throw e;
    }
    for (const c of cancelled) {
      const cid = t.clientIdFor({ i: c.orderId, c: c.clientOrderId, C: c.origClientOrderId ?? '', x: 'CANCELED' });
      if (!cid) continue;
      const o = t.get(cid)!;
      if (cmp(o.filled, dec(c.executedQty)) < 0) await this.resolve(cid);
      else t.canceled(cid, reason, false, c.orderId);
    }
    // Live orders that were not in the cancelled list: filled meanwhile, or still in flight.
    await Promise.all(
      t
        .live()
        .filter((o) => o.exchangeId !== null && !this.inflight.has(o.clientId))
        .map((o) => this.resolve(o.clientId)),
    );
  }

  private async market(clientId: string, side: 'BUY' | 'SELL', qty: string): Promise<void> {
    const t = this.o.tracker;
    this.stats.markets += 1;
    const r = roundMarket(this.o.rules, qty);
    t.register(clientId, 'market', side, '0', r.ok ? r.qty : qty);
    if (!r.ok) {
      this.stats.localRejects += 1;
      t.reject(clientId, `refused locally: ${r.reason}`);
      return;
    }
    try {
      const res = await this.o.rest.newOrder({
        symbol: this.o.symbol,
        side,
        type: 'MARKET',
        quantity: r.qty,
        newClientOrderId: clientId,
        newOrderRespType: 'FULL',
      });
      t.applyOrder(res, clientId);
    } catch (e) {
      if (e instanceof BinanceError) t.reject(clientId, e.msg);
      else if (e instanceof UnknownOutcome) {
        this.stats.unknownOutcomes += 1;
        await this.resolve(clientId);
      } else throw e;
    }
  }

  // Learns an order's true state from the exchange (order lookup + its trades) and applies it.
  // Retries until the exchange answers; concurrent calls for one clientId share one lookup.
  resolve(clientId: string): Promise<void> {
    const existing = this.resolving.get(clientId);
    if (existing) return existing;
    const p = this.resolveLoop(clientId).finally(() => this.resolving.delete(clientId));
    this.resolving.set(clientId, p);
    return p;
  }

  private async resolveLoop(clientId: string): Promise<void> {
    const t = this.o.tracker;
    for (let attempt = 0; ; attempt++) {
      try {
        let doc: OrderResponse;
        try {
          doc = await this.o.rest.getOrder(this.o.symbol, clientId);
        } catch (e) {
          if (e instanceof BinanceError && e.code === ERR.NO_SUCH_ORDER) {
            t.reject(clientId, 'order not found on the exchange');
            const o = t.get(clientId);
            if (o && !t.isTerminal(o)) t.canceled(clientId, 'not found on the exchange');
            return;
          }
          throw e;
        }
        const o = t.get(clientId);
        if (o && cmp(o.filled, dec(doc.executedQty)) < 0) {
          t.applyTrades(clientId, await this.o.rest.myTrades(this.o.symbol, doc.orderId), doc.status);
        }
        t.applyOrder(doc, clientId);
        return;
      } catch (e) {
        if (attempt >= 50) throw e;
        this.log(`lookup ${clientId} (attempt ${attempt + 1}): ${String(e)}`);
        await new Promise((r) => setTimeout(r, Math.min(5_000, (this.o.lookupRetryMs ?? 200) * 2 ** attempt)));
      }
    }
  }
}
