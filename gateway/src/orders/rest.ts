// Signed Binance spot REST client for order execution.
//
// Every request goes through the rate limiter first (cost from Binance's
// request-weight table, priority: cancels before orders before queries) and
// hands the response headers back to it. Signed requests carry `timestamp`
// in exchange time (local clock + offset measured against GET /api/v3/time)
// and `recvWindow`; a -1021 (timestamp outside recvWindow) re-measures the
// offset and is retried once. A request that times out or loses its
// connection has an UNKNOWN outcome: it is raised as `UnknownOutcome`, never
// as a rejection, so callers must look the order up before deciding.

import type { RawSymbol } from './filters.ts';
import type { Cost, Priority, RateLimiter } from './rateLimiter.ts';
import { type Params, signQuery, queryString, type Signer } from './signing.ts';

export class BinanceError extends Error {
  constructor(
    readonly status: number,
    readonly code: number,
    readonly msg: string,
    readonly data?: unknown,
  ) {
    super(`Binance ${status} ${code}: ${msg}`);
  }
}

// The request may or may not have reached the matching engine.
export class UnknownOutcome extends Error {}

// Binance error codes the executor reacts to.
export const ERR = {
  TOO_MANY_REQUESTS: -1003,
  TIMESTAMP: -1021,
  NEW_ORDER_REJECTED: -2010, // includes "Order would immediately match and take." for LIMIT_MAKER
  CANCEL_REJECTED: -2011, // "Unknown order sent." (already filled, cancelled, or never existed)
  NO_SUCH_ORDER: -2013, // "Order does not exist."
  CANCEL_REPLACE_PARTIAL: -2021,
  CANCEL_REPLACE_FAILED: -2022,
} as const;

export interface OrderResponse {
  symbol: string;
  orderId: number;
  clientOrderId: string;
  origClientOrderId?: string;
  price: string;
  origQty: string;
  executedQty: string;
  cummulativeQuoteQty?: string;
  status: string;
  type: string;
  side: 'BUY' | 'SELL';
  transactTime?: number;
  time?: number;
  fills?: { price: string; qty: string; commission: string; commissionAsset: string; tradeId: number }[];
}

export interface CancelReplaceResult {
  cancelResult: 'SUCCESS' | 'FAILURE' | 'NOT_ATTEMPTED';
  newOrderResult: 'SUCCESS' | 'FAILURE' | 'NOT_ATTEMPTED';
  cancelResponse: OrderResponse | { code: number; msg: string };
  newOrderResponse: OrderResponse | { code: number; msg: string } | null;
}

export interface MyTrade {
  id: number;
  orderId: number;
  price: string;
  qty: string;
  commission: string;
  commissionAsset: string;
  time: number;
  isBuyer: boolean;
  isMaker: boolean;
}

export interface AccountInfo {
  balances: { asset: string; free: string; locked: string }[];
}

export interface ExchangeInfo {
  serverTime: number;
  rateLimits: { rateLimitType: string; interval: string; intervalNum: number; limit: number }[];
  symbols: RawSymbol[];
}

export interface RestOptions {
  baseUrl: string;
  signer?: Signer;
  limiter: RateLimiter;
  recvWindowMs: number;
  timeoutMs: number;
  fetchImpl?: typeof fetch;
  now?: () => number; // local wall clock
}

// Weights from Binance's request-weight table (spot, at build time).
const W = {
  time: { weight: 1, orders: 0 },
  exchangeInfo: { weight: 20, orders: 0 },
  newOrder: { weight: 1, orders: 1 },
  cancelOrder: { weight: 1, orders: 0 },
  cancelReplace: { weight: 1, orders: 1 },
  cancelOpen: { weight: 1, orders: 0 },
  openOrders: { weight: 6, orders: 0 },
  account: { weight: 20, orders: 0 },
  getOrder: { weight: 4, orders: 0 },
  myTradesByOrder: { weight: 5, orders: 0 },
  bookTicker: { weight: 2, orders: 0 },
} satisfies Record<string, Cost>;

export class BinanceRest {
  offsetMs = 0; // exchange time - local time
  readonly calls: Record<string, number> = {};
  private readonly fetchImpl: typeof fetch;
  private readonly now: () => number;

  constructor(private readonly o: RestOptions) {
    this.fetchImpl = o.fetchImpl ?? fetch;
    this.now = o.now ?? Date.now;
  }

  serverNow(): number {
    return Math.round(this.now() + this.offsetMs);
  }

  get signer(): Signer | undefined {
    return this.o.signer;
  }

  async syncTime(): Promise<number> {
    const t0 = this.now();
    const body = (await this.request(
      'GET',
      '/api/v3/time',
      {},
      { signed: false, cost: W.time, priority: 'query' },
    )) as {
      serverTime: number;
    };
    const t1 = this.now();
    this.offsetMs = body.serverTime - (t0 + t1) / 2;
    return this.offsetMs;
  }

  exchangeInfo(symbol: string): Promise<ExchangeInfo> {
    return this.request(
      'GET',
      '/api/v3/exchangeInfo',
      { symbol },
      { signed: false, cost: W.exchangeInfo, priority: 'query' },
    ) as Promise<ExchangeInfo>;
  }

  bookTicker(symbol: string): Promise<{ bidPrice: string; bidQty: string; askPrice: string; askQty: string }> {
    return this.request(
      'GET',
      '/api/v3/ticker/bookTicker',
      { symbol },
      { signed: false, cost: W.bookTicker, priority: 'query' },
    ) as Promise<{
      bidPrice: string;
      bidQty: string;
      askPrice: string;
      askQty: string;
    }>;
  }

  newOrder(p: Params): Promise<OrderResponse> {
    return this.request('POST', '/api/v3/order', p, {
      signed: true,
      cost: W.newOrder,
      priority: 'order',
    }) as Promise<OrderResponse>;
  }

  cancelOrder(p: Params): Promise<OrderResponse> {
    return this.request('DELETE', '/api/v3/order', p, {
      signed: true,
      cost: W.cancelOrder,
      priority: 'cancel',
    }) as Promise<OrderResponse>;
  }

  cancelReplace(p: Params): Promise<CancelReplaceResult> {
    return this.request('POST', '/api/v3/order/cancelReplace', p, {
      signed: true,
      cost: W.cancelReplace,
      priority: 'order',
    }) as Promise<CancelReplaceResult>;
  }

  cancelOpenOrders(symbol: string): Promise<OrderResponse[]> {
    return this.request(
      'DELETE',
      '/api/v3/openOrders',
      { symbol },
      { signed: true, cost: W.cancelOpen, priority: 'cancel' },
    ) as Promise<OrderResponse[]>;
  }

  openOrders(symbol: string): Promise<OrderResponse[]> {
    return this.request(
      'GET',
      '/api/v3/openOrders',
      { symbol },
      { signed: true, cost: W.openOrders, priority: 'query' },
    ) as Promise<OrderResponse[]>;
  }

  account(): Promise<AccountInfo> {
    return this.request(
      'GET',
      '/api/v3/account',
      { omitZeroBalances: true },
      { signed: true, cost: W.account, priority: 'query' },
    ) as Promise<AccountInfo>;
  }

  getOrder(symbol: string, origClientOrderId: string): Promise<OrderResponse> {
    return this.request(
      'GET',
      '/api/v3/order',
      { symbol, origClientOrderId },
      { signed: true, cost: W.getOrder, priority: 'query' },
    ) as Promise<OrderResponse>;
  }

  myTrades(symbol: string, orderId: number): Promise<MyTrade[]> {
    return this.request(
      'GET',
      '/api/v3/myTrades',
      { symbol, orderId },
      { signed: true, cost: W.myTradesByOrder, priority: 'query' },
    ) as Promise<MyTrade[]>;
  }

  private async request(
    method: 'GET' | 'POST' | 'DELETE',
    path: string,
    params: Params,
    opt: { signed: boolean; cost: Cost; priority: Priority },
    retried = false,
  ): Promise<unknown> {
    this.calls[path] = (this.calls[path] ?? 0) + 1;
    const ticket = await this.o.limiter.acquire(opt.cost, opt.priority);
    let query: string;
    const headers: Record<string, string> = {};
    if (opt.signed) {
      const s = this.o.signer;
      if (!s) {
        ticket.done();
        throw new Error(`${path}: no API key configured`);
      }
      query = signQuery(s, { ...params, recvWindow: this.o.recvWindowMs, timestamp: this.serverNow() });
      headers['X-MBX-APIKEY'] = s.apiKey;
    } else {
      query = queryString(params);
    }
    const url = `${this.o.baseUrl}${path}${query ? `?${query}` : ''}`;
    let res: Response;
    try {
      res = await this.fetchImpl(url, { method, headers, signal: AbortSignal.timeout(this.o.timeoutMs) });
    } catch (e) {
      ticket.done();
      // GETs are safe to call unknown failures plain errors; writes may have happened.
      if (method === 'GET') throw new Error(`${method} ${path}: ${String(e)}`);
      throw new UnknownOutcome(`${method} ${path}: ${String(e)}`);
    }
    ticket.done(res.headers, res.status);
    let text: string;
    try {
      text = await res.text();
    } catch (e) {
      if (method === 'GET') throw new Error(`${method} ${path}: body lost: ${String(e)}`);
      throw new UnknownOutcome(`${method} ${path}: body lost: ${String(e)}`);
    }
    let body: unknown;
    try {
      body = text.length ? JSON.parse(text) : {};
    } catch {
      if (res.ok || res.status >= 500) {
        if (method === 'GET') throw new Error(`${method} ${path}: HTTP ${res.status}, body not JSON`);
        throw new UnknownOutcome(`${method} ${path}: HTTP ${res.status}, body not JSON`);
      }
      throw new BinanceError(res.status, 0, text.slice(0, 200));
    }
    if (res.ok) return body;
    const b = body as { code?: number; msg?: string; data?: unknown };
    // 5xx: Binance documents that the execution status is then unknown.
    if (res.status >= 500 && method !== 'GET')
      throw new UnknownOutcome(`${method} ${path}: HTTP ${res.status} ${b.msg ?? ''}`);
    if (b.code === ERR.TIMESTAMP && opt.signed && !retried) {
      await this.syncTime();
      return this.request(method, path, params, opt, true);
    }
    throw new BinanceError(res.status, b.code ?? 0, b.msg ?? text.slice(0, 200), b.data);
  }
}
