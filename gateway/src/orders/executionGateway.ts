// The order-execution side of the gateway, assembled: REST client + rate
// limiter, order tracker, quote executor, user-data stream, reconciler and the
// engine heartbeat rule.
//
// Safety rules held here:
//   - start: measure the clock offset, read the symbol's filters and rate limits,
//     subscribe to user data, then reconcile (leftover orders from a previous
//     run are cancelled unless the engine recognises them)
//   - blind (user-data stream down): fills could be missed, so every open order is
//     cancelled and new quotes are refused until the stream is back and a
//     reconciliation has run; cancels always pass
//   - engine lost (three missed heartbeats or the socket closed): cancel every
//     open order, retrying until it succeeds; when the engine returns, reconcile

import type { GatewayConfig } from '../config.ts';
import type { EngineOrder } from '../engineLink.ts';
import type { WireMessage } from '../protocol.ts';
import { parseSymbolRules, type SymbolRules } from './filters.ts';
import { CancelAllOnSilence } from './heartbeat.ts';
import { OrderTracker, type ExecutionReport } from './orderTracker.ts';
import { QuoteExecutor } from './quoteExecutor.ts';
import { DEFAULT_LIMITS, parseRateLimits, RateLimiter } from './rateLimiter.ts';
import { Reconciler, type ReconcileReport } from './reconcile.ts';
import { BinanceRest } from './rest.ts';
import type { Signer } from './signing.ts';
import { UserDataStream, type UserEvent } from './userDataStream.ts';

export interface ExecutionGatewayOptions {
  symbol: string;
  restUrl: string;
  wsUrl: string;
  signer: Signer;
  cfg: GatewayConfig;
  toEngine: (msg: WireMessage) => boolean; // false when the engine is not connected
  cancelWhenBlind?: boolean; // default true
  orderRetainMs?: number; // how long finished orders stay resolvable (default 1 h)
  log?: (msg: string) => void;
  WebSocketImpl?: typeof WebSocket;
  fetchImpl?: typeof fetch;
}

export class ExecutionGateway {
  readonly limiter: RateLimiter;
  readonly rest: BinanceRest;
  rules!: SymbolRules;
  tracker!: OrderTracker;
  executor!: QuoteExecutor;
  userData!: UserDataStream;
  reconciler!: Reconciler;
  private readonly silence: CancelAllOnSilence;
  private blind = true;
  private started = false;
  private subscribedOnce = false;
  private firstSubscribe: (() => void) | null = null;
  readonly balances = new Map<string, { free: string; locked: string }>();
  readonly events: string[] = []; // recent operational events, for the status line and tests

  constructor(private readonly o: ExecutionGatewayOptions) {
    const c = o.cfg;
    this.limiter = new RateLimiter(DEFAULT_LIMITS, {
      softFraction: c.rate_soft_fraction,
      cancelFraction: c.rate_cancel_fraction,
      now: () => this.rest.serverNow(),
    });
    this.rest = new BinanceRest({
      baseUrl: o.restUrl,
      signer: o.signer,
      limiter: this.limiter,
      recvWindowMs: c.recv_window_ms,
      timeoutMs: c.request_timeout_s * 1000,
      fetchImpl: o.fetchImpl,
    });
    this.silence = new CancelAllOnSilence({
      cancelAll: (r) => this.executor.cancelAll(r),
      retryMs: c.backoff_min_s * 1000,
      log: (m) => this.note(m),
    });
  }

  private note(m: string): void {
    this.events.push(`${new Date().toISOString()} ${m}`);
    if (this.events.length > 200) this.events.shift();
    this.o.log?.(m);
  }

  get isBlind(): boolean {
    return this.blind;
  }

  async start(): Promise<ReconcileReport> {
    const c = this.o.cfg;
    await this.rest.syncTime();
    const info = await this.rest.exchangeInfo(this.o.symbol);
    const raw = info.symbols.find((s) => s.symbol === this.o.symbol);
    if (!raw) throw new Error(`exchangeInfo has no ${this.o.symbol}`);
    this.rules = parseSymbolRules(raw);
    if (!this.rules.cancelReplaceAllowed) this.note(`${this.o.symbol}: cancel-replace not allowed; replace will fail`);
    const limits = parseRateLimits(info.rateLimits);
    if (limits.length) this.limiter.setLimits(limits);

    this.tracker = new OrderTracker({
      symbol: this.o.symbol,
      quoteAsset: this.rules.quoteAsset,
      retainMs: this.o.orderRetainMs,
      emit: (m) => {
        this.o.toEngine(m);
      },
      log: (m) => this.note(m),
    });
    this.executor = new QuoteExecutor({
      symbol: this.o.symbol,
      rest: this.rest,
      rules: this.rules,
      tracker: this.tracker,
      onReconcileAck: (keep) => this.reconciler.onAck(keep),
      log: (m) => this.note(m),
    });
    this.reconciler = new Reconciler({
      symbol: this.o.symbol,
      baseAsset: this.rules.baseAsset,
      quoteAsset: this.rules.quoteAsset,
      rest: this.rest,
      tracker: this.tracker,
      executor: this.executor,
      sendToEngine: (m) => this.o.toEngine(m),
      ackTimeoutMs: c.reconcile_ack_timeout_s * 1000,
      log: (m) => this.note(m),
    });
    this.userData = new UserDataStream({
      url: this.o.wsUrl,
      signer: this.o.signer,
      serverNow: () => this.rest.serverNow(),
      recvWindowMs: c.recv_window_ms,
      pingMs: c.user_data_ping_s * 1000,
      timeoutMs: c.user_data_timeout_s * 1000,
      minBackoffMs: c.backoff_min_s * 1000,
      maxBackoffMs: c.backoff_max_s * 1000,
      onEvent: (ev) => this.onUserEvent(ev),
      onSubscribed: () => this.onSubscribed(),
      onDown: (r) => this.onBlind(r),
      log: (m) => this.note(m),
      WebSocketImpl: this.o.WebSocketImpl,
    });
    const subscribed = new Promise<void>((r) => (this.firstSubscribe = r));
    this.userData.start();
    await subscribed;
    this.started = true;
    const report = await this.reconciler.request('startup');
    this.blind = false;
    return report;
  }

  async stop(cancelOpen = true): Promise<void> {
    if (cancelOpen && this.started) {
      try {
        await this.executor.cancelAll('gateway stopping');
      } catch (e) {
        this.note(`stop: cancel-all failed: ${String(e)}`);
      }
    }
    this.userData?.stop();
    await this.executor?.idle();
  }

  // An order message from the engine.
  handle(msg: EngineOrder): Promise<void> {
    if (this.blind && (msg.type === 'place' || msg.type === 'replace' || msg.type === 'market')) {
      const t = Date.now();
      // A replace while blind still pulls the old quote.
      const reject = (): void => {
        this.o.toEngine({
          v: 1,
          ts: t,
          rts: t,
          lat: [],
          type: 'order_reject',
          clientId: msg.clientId,
          reason: 'blind: user-data stream down, quotes refused',
        });
      };
      if (msg.type === 'replace') {
        reject();
        return this.executor.handle({ ...msg, type: 'cancel', clientId: msg.cancelClientId } as EngineOrder);
      }
      reject();
      return Promise.resolve();
    }
    return this.executor.handle(msg);
  }

  // Three missed engine heartbeats, or the engine socket closed.
  engineLost(reason: string): Promise<void> {
    return this.silence.trip(reason);
  }

  engineConnected(): Promise<ReconcileReport | undefined> {
    this.silence.recovered();
    if (!this.started) return Promise.resolve(undefined);
    return this.reconciler.request('engine connected').catch((e: unknown) => {
      this.note(`reconcile failed: ${String(e)}`);
      return undefined;
    });
  }

  private onUserEvent(ev: UserEvent): void {
    if (ev.e === 'executionReport') {
      this.tracker.applyExecutionReport(ev as ExecutionReport);
    } else if (ev.e === 'outboundAccountPosition') {
      const b = (ev as Extract<UserEvent, { e: 'outboundAccountPosition' }>).B;
      for (const x of b) this.balances.set(x.a, { free: x.f, locked: x.l });
    }
  }

  private onSubscribed(): void {
    if (!this.subscribedOnce) {
      this.subscribedOnce = true;
      this.firstSubscribe?.();
      return;
    }
    this.note('user data back: reconciling');
    this.reconciler
      .request('user-data reconnect')
      .then(() => {
        if (this.userData.subscribed) this.blind = false;
      })
      .catch((e) => this.note(`reconcile failed: ${String(e)}`));
  }

  private onBlind(reason: string): void {
    if (!this.started) return;
    this.blind = true;
    this.note(`blind (${reason})`);
    if (this.o.cancelWhenBlind ?? true) {
      this.executor
        .cancelAll(`blind: ${reason}`)
        .catch((e) => this.note(`cancel-all while blind failed: ${String(e)}`));
    }
  }
}
