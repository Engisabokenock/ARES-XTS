// Reconciliation after any reconnect (user-data stream, engine link) and at start.
//
//   1. Fetch open orders (GET /api/v3/openOrders) and balances (GET /api/v3/account).
//   2. Every order the gateway thinks is live but is no longer open: look it up and
//      recover what happened while we were blind (missed fills by trade id, cancels).
//      Every open order with more executed than we have seen: recover its trades.
//   3. Send `reconcile` to the engine with the open orders and balances, and wait
//      for `reconcile_ack` naming the orders it recognises.
//   4. Cancel every open order the engine did not keep. If the engine is not
//      connected or does not answer within gateway.reconcile_ack_timeout_s, it
//      keeps nothing: every open order is cancelled.
// Runs never overlap; a request during a run schedules exactly one more run.

import { cmp, dec } from './decimal.ts';
import type { OrderTracker } from './orderTracker.ts';
import type { QuoteExecutor } from './quoteExecutor.ts';
import { BinanceError, ERR, type BinanceRest, type OrderResponse } from './rest.ts';
import type { Balance, OpenOrder, WireMessage } from '../protocol.ts';

export interface ReconcileOptions {
  symbol: string;
  baseAsset: string;
  quoteAsset: string;
  rest: BinanceRest;
  tracker: OrderTracker;
  executor: QuoteExecutor;
  sendToEngine: (msg: WireMessage) => boolean; // false when the engine is not connected
  ackTimeoutMs: number;
  now?: () => number;
  log?: (msg: string) => void;
}

export interface ReconcileReport {
  reason: string;
  open: number;
  recovered: number; // orders whose missed outcome was applied
  kept: string[];
  cancelled: string[];
  balances: Balance[];
  engineAnswered: boolean;
}

export class Reconciler {
  private running: Promise<ReconcileReport> | null = null;
  private again: string | null = null;
  private next: Promise<ReconcileReport> | null = null;
  private ackWaiter: ((keep: string[]) => void) | null = null;
  private readonly now: () => number;
  readonly history: ReconcileReport[] = [];

  constructor(private readonly o: ReconcileOptions) {
    this.now = o.now ?? Date.now;
  }

  // Called by the executor when the engine answers.
  onAck(keep: string[]): void {
    const w = this.ackWaiter;
    this.ackWaiter = null;
    w?.(keep);
  }

  get busy(): boolean {
    return this.running !== null;
  }

  // Schedules a run; resolves with the report of the run that covers this request.
  request(reason: string): Promise<ReconcileReport> {
    if (!this.running) return this.start(reason);
    this.again = this.again ? `${this.again}; ${reason}` : reason;
    if (!this.next) {
      const go = (): Promise<ReconcileReport> => {
        const r = this.again ?? reason;
        this.again = null;
        this.next = null;
        return this.start(r);
      };
      this.next = this.running.then(go, go);
    }
    return this.next;
  }

  private start(reason: string): Promise<ReconcileReport> {
    const p: Promise<ReconcileReport> = this.run(reason).finally(() => {
      if (this.running === p) this.running = null;
    });
    this.running = p;
    return p;
  }

  private async run(reason: string): Promise<ReconcileReport> {
    const { rest, tracker, executor, symbol } = this.o;
    await executor.idle(); // let requests in flight land first
    const [open, account] = await Promise.all([rest.openOrders(symbol), rest.account()]);
    const openIds = new Set(open.map((x) => x.orderId));

    // Missed outcomes: live in our book, gone from the exchange; or more executed than we saw.
    let recovered = 0;
    const lookups: Promise<void>[] = [];
    for (const t of tracker.live()) {
      if (t.exchangeId !== null && !openIds.has(t.exchangeId)) {
        recovered++;
        lookups.push(executor.resolve(t.clientId));
      } else if (t.exchangeId === null && !open.some((x) => x.clientOrderId === t.clientId)) {
        recovered++;
        lookups.push(executor.resolve(t.clientId));
      }
    }
    for (const x of open) {
      const t = tracker.byOrderId(x.orderId) ?? tracker.get(x.clientOrderId);
      if (!t) continue;
      if (t.exchangeId === null || !t.acked) tracker.applyOrder(x, t.clientId);
      if (cmp(t.filled, dec(x.executedQty)) < 0) {
        recovered++;
        lookups.push(executor.resolve(t.clientId));
      }
    }
    await Promise.all(lookups);

    const assets = new Set([this.o.baseAsset, this.o.quoteAsset]);
    const balances: Balance[] = account.balances
      .filter((b) => assets.has(b.asset) || Number(b.free) > 0 || Number(b.locked) > 0)
      .map((b) => ({ asset: b.asset, free: normal(b.free), locked: normal(b.locked) }));
    const orders: OpenOrder[] = open.map((x) => ({
      clientId: x.clientOrderId.slice(0, 36),
      exchangeId: String(x.orderId),
      side: x.side,
      price: normal(x.price),
      qty: normal(x.origQty),
      filled: normal(x.executedQty),
    }));

    // Ask the engine which of these it recognises.
    const keepList = await this.askEngine({ reason, orders, balances });
    const keep = new Set(keepList ?? []);

    // Cancel what the engine does not recognise; adopt what it keeps but we did not know.
    const cancelled: string[] = [];
    const kept: string[] = [];
    for (const x of open) {
      if (keep.has(x.clientOrderId)) {
        kept.push(x.clientOrderId);
        if (!tracker.get(x.clientOrderId)) {
          const a = tracker.register(x.clientOrderId, 'quote', x.side, normal(x.price), normal(x.origQty), true);
          tracker.applyOrder(x, a.clientId);
        }
        continue;
      }
      cancelled.push(x.clientOrderId);
    }
    await Promise.all(open.filter((x) => !keep.has(x.clientOrderId)).map((x) => this.cancelOne(x)));

    const report: ReconcileReport = {
      reason,
      open: open.length,
      recovered,
      kept,
      cancelled,
      balances,
      engineAnswered: keepList !== null,
    };
    this.history.push(report);
    if (this.history.length > 100) this.history.splice(0, this.history.length - 100); // bounded
    if (this.history.length > 100) this.history.shift();
    this.o.log?.(
      `reconciled (${reason}): ${open.length} open, ${recovered} recovered, ${kept.length} kept, ${cancelled.length} cancelled` +
        (keepList === null ? ' (engine did not answer: nothing kept)' : ''),
    );
    return report;
  }

  // The engine's keep list, or null when it is not connected or does not answer in time.
  private askEngine(body: { reason: string; orders: OpenOrder[]; balances: Balance[] }): Promise<string[] | null> {
    return new Promise((resolve) => {
      const timer = setTimeout(() => {
        this.ackWaiter = null;
        resolve(null);
      }, this.o.ackTimeoutMs);
      this.ackWaiter = (keep) => {
        clearTimeout(timer);
        resolve(keep);
      };
      const t = this.now();
      if (!this.o.sendToEngine({ v: 1, ts: t, rts: t, lat: [], type: 'reconcile', ...body })) {
        clearTimeout(timer);
        this.ackWaiter = null;
        resolve(null);
      }
    });
  }

  private async cancelOne(x: OrderResponse): Promise<void> {
    const { rest, tracker, executor, symbol } = this.o;
    const known = tracker.byOrderId(x.orderId) ?? tracker.get(x.clientOrderId);
    try {
      const res = await rest.cancelOrder({ symbol, orderId: x.orderId });
      if (known) {
        if (cmp(known.filled, dec(res.executedQty)) < 0) await executor.resolve(known.clientId);
        else tracker.canceled(known.clientId, 'reconcile: not recognised by the engine', false, res.orderId);
      }
    } catch (e) {
      if (e instanceof BinanceError && (e.code === ERR.CANCEL_REJECTED || e.code === ERR.NO_SUCH_ORDER)) {
        if (known) await executor.resolve(known.clientId); // filled or cancelled meanwhile
        return;
      }
      throw e;
    }
  }
}

function normal(s: string): string {
  // "0.00010000" -> "0.0001", "1.00000000" -> "1": canonical decimals for the wire.
  if (!s.includes('.')) return s;
  const t = s.replace(/0+$/, '').replace(/\.$/, '');
  return t === '' ? '0' : t;
}
