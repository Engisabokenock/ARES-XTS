// The mock venue: Binance spot REST endpoints and the WebSocket API user-data
// stream on 127.0.0.1, backed by the matching engine (mock/matching.ts) and the
// offline mock exchange's book (market-data/mockSource.ts).
//
// It is strict where Binance is strict, so integration tests mean something:
// every SIGNED request must carry X-MBX-APIKEY, a valid HMAC-SHA256 signature
// over the exact query string and a timestamp inside recvWindow; request
// weight and order counts are tracked in fixed windows, returned in the same
// headers Binance uses, and enforced with 429 / -1003. Faults can be injected:
// responses lost after the request was executed (unknown outcome), 500s,
// dropped or refused user-data connections, and fills while the gateway is blind.

import { createHmac } from 'node:crypto';
import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';

import { MockSource } from '../market-data/mockSource.ts';
import type { SourceHandlers } from '../market-data/source.ts';
import { MatchingEngine, VenueError } from './matching.ts';
import { acceptUpgrade, type WsConnection } from './wsServer.ts';

export interface MockVenueOptions {
  apiKey: string;
  apiSecret: string;
  symbol?: string;
  seed?: number;
  stepMs?: number; // real milliseconds between mock market steps
  weightPerMinute?: number;
  ordersPer10s?: number;
  ordersPerDay?: number;
  makerFee?: number;
  takerFee?: number;
  balances?: Record<string, number>;
  market?: Partial<SourceHandlers>; // also receive the market data (e.g. a gateway under test)
  now?: () => number;
  history?: number; // orders and trades kept for lookups (soak tests shrink it to reach the cap)
}

type Fault = 'drop-after' | 'drop-before' | 'http500';

const WEIGHT: Record<string, number> = {
  'GET /api/v3/time': 1,
  'GET /api/v3/exchangeInfo': 20,
  'GET /api/v3/ticker/bookTicker': 2,
  'POST /api/v3/order': 1,
  'DELETE /api/v3/order': 1,
  'POST /api/v3/order/cancelReplace': 1,
  'DELETE /api/v3/openOrders': 1,
  'GET /api/v3/openOrders': 6,
  'GET /api/v3/account': 20,
  'GET /api/v3/order': 4,
  'GET /api/v3/myTrades': 5,
};
const ORDER_ENDPOINTS = new Set(['POST /api/v3/order', 'POST /api/v3/order/cancelReplace']);
const UNSIGNED = new Set(['GET /api/v3/time', 'GET /api/v3/exchangeInfo', 'GET /api/v3/ticker/bookTicker']);

export class MockVenue {
  readonly source: MockSource;
  readonly engine: MatchingEngine;
  readonly symbol: string;
  readonly stats = { requests: 0, rejected429: 0, badSignatures: 0, badTimestamps: 0, wsConnections: 0, faults: 0 };
  readonly calls: Record<string, number> = {};
  private server: Server | null = null;
  private readonly ws = new Set<WsConnection>();
  private readonly subscribed = new Map<WsConnection, number>();
  private subSeq = 0;
  private refuseWsUntil = 0;
  private faults: Fault[] = [];
  private weight = { start: 0, used: 0 };
  private o10 = { start: 0, used: 0 };
  private oDay = { start: 0, used: 0 };
  private marketPaused = false;
  private readonly now: () => number;
  restUrl = '';
  wsUrl = '';

  constructor(private readonly o: MockVenueOptions) {
    this.symbol = o.symbol ?? 'BTCUSDT';
    this.now = o.now ?? Date.now;
    this.source = new MockSource({ symbol: this.symbol, seed: o.seed ?? 7, realtime: true, stepMs: o.stepMs ?? 20 });
    this.engine = new MatchingEngine({
      symbol: this.symbol,
      base: 'BTC',
      quote: 'USDT',
      book: { bids: this.source.bids, asks: this.source.asks },
      balances: o.balances ?? { BTC: 1, USDT: 100_000 },
      makerFee: o.makerFee ?? 0.001,
      takerFee: o.takerFee ?? 0.001,
      now: this.now,
      onEvent: (ev) => this.push(ev),
      history: o.history,
    });
  }

  async start(): Promise<{ restUrl: string; wsUrl: string }> {
    const m = this.o.market;
    this.source.start({
      onOpen: () => m?.onOpen?.(),
      onClose: (r) => m?.onClose?.(r),
      onWatchdog: () => m?.onWatchdog?.(),
      onDepth: (ev, t) => {
        if (this.marketPaused) return;
        this.engine.onDepth(ev);
        m?.onDepth?.(ev, t);
      },
      onTrade: (ev, t) => {
        if (this.marketPaused) return;
        this.engine.onTrade(ev);
        m?.onTrade?.(ev, t);
      },
    });
    const server = createServer((req, res) => this.onRequest(req, res));
    server.on('upgrade', (req, sock) => {
      if (!req.url?.startsWith('/ws-api/v3') || this.now() < this.refuseWsUntil) {
        sock.end('HTTP/1.1 503 Service Unavailable\r\n\r\n');
        return;
      }
      const c = acceptUpgrade(req, sock);
      if (!c) return;
      this.stats.wsConnections += 1;
      this.ws.add(c);
      c.onText = (t) => this.onWsText(c, t);
      c.onClose = () => {
        this.ws.delete(c);
        this.subscribed.delete(c);
      };
    });
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    this.server = server;
    this.restUrl = `http://127.0.0.1:${port}`;
    this.wsUrl = `ws://127.0.0.1:${port}/ws-api/v3`;
    return { restUrl: this.restUrl, wsUrl: this.wsUrl };
  }

  async stop(): Promise<void> {
    this.source.stop();
    for (const c of this.ws) c.destroy();
    this.server?.closeAllConnections();
    await new Promise<void>((r) => (this.server ? this.server.close(() => r()) : r()));
  }

  // --- fault injection -----------------------------------------------------

  // Drops every user-data connection (no close handshake), and refuses new ones for `refuseMs`.
  dropUserData(refuseMs = 0): void {
    this.refuseWsUntil = this.now() + refuseMs;
    for (const c of [...this.ws]) c.destroy();
  }

  // The next n REST requests suffer this fault.
  failNext(n: number, fault: Fault): void {
    for (let i = 0; i < n; i++) this.faults.push(fault);
  }

  pauseMarket(paused: boolean): void {
    this.marketPaused = paused;
  }

  get subscriptions(): number {
    return this.subscribed.size;
  }

  // --- REST ------------------------------------------------------------------

  private roll(w: { start: number; used: number }, interval: number, t: number): void {
    const s = Math.floor(t / interval) * interval;
    if (s !== w.start) {
      w.start = s;
      w.used = 0;
    }
  }

  private onRequest(req: IncomingMessage, res: ServerResponse): void {
    this.stats.requests += 1;
    const url = new URL(req.url ?? '/', 'http://x');
    const key = `${req.method} ${url.pathname}`;
    this.calls[key] = (this.calls[key] ?? 0) + 1;
    const send = (status: number, body: unknown, headers: Record<string, string> = {}): void => {
      res.writeHead(status, { 'content-type': 'application/json', ...headers });
      res.end(JSON.stringify(body));
    };
    const weight = WEIGHT[key];
    if (weight === undefined) return send(404, { code: -1000, msg: `unknown endpoint ${key}` });

    const fault = this.faults.shift();
    if (fault === 'drop-before') {
      this.stats.faults += 1;
      req.socket.destroy();
      return;
    }

    const t = this.now();
    this.roll(this.weight, 60_000, t);
    this.roll(this.o10, 10_000, t);
    this.roll(this.oDay, 86_400_000, t);
    const isOrder = ORDER_ENDPOINTS.has(key);
    const wl = this.o.weightPerMinute ?? 6_000;
    const ol = this.o.ordersPer10s ?? 100;
    const od = this.o.ordersPerDay ?? 200_000;
    this.weight.used += weight;
    const headers: Record<string, string> = { 'x-mbx-used-weight-1m': String(this.weight.used) };
    if (this.weight.used > wl) {
      this.stats.rejected429 += 1;
      return send(429, { code: -1003, msg: 'Too much request weight used.' }, { ...headers, 'retry-after': '1' });
    }
    if (isOrder) {
      this.o10.used += 1;
      this.oDay.used += 1;
      headers['x-mbx-order-count-10s'] = String(this.o10.used);
      headers['x-mbx-order-count-1d'] = String(this.oDay.used);
      if (this.o10.used > ol || this.oDay.used > od) {
        this.stats.rejected429 += 1;
        return send(429, { code: -1015, msg: 'Too many new orders.' }, { ...headers, 'retry-after': '1' });
      }
    }

    const raw = req.url?.split('?')[1] ?? '';
    const params = Object.fromEntries(url.searchParams.entries());
    if (!UNSIGNED.has(key)) {
      const err = this.verify(req, raw, params, t);
      if (err) return send(err.status, { code: err.code, msg: err.message }, headers);
    }

    let status = 200;
    let body: unknown;
    try {
      body = this.route(key, params);
    } catch (e) {
      if (!(e instanceof VenueError)) throw e;
      status = e.status;
      body = { code: e.code, msg: e.message, ...(e.data !== undefined ? { data: e.data } : {}) };
    }
    if (fault === 'drop-after') {
      this.stats.faults += 1;
      req.socket.destroy(); // executed, but the client never hears
      return;
    }
    if (fault === 'http500') {
      this.stats.faults += 1;
      return send(500, { code: -1000, msg: 'An unknown error occurred while processing the request.' }, headers);
    }
    send(status, body, headers);
  }

  private verify(req: IncomingMessage, raw: string, p: Record<string, string>, t: number): VenueError | null {
    if (req.headers['x-mbx-apikey'] !== this.o.apiKey) return new VenueError(401, -2014, 'API-key format invalid.');
    const i = raw.lastIndexOf('&signature=');
    if (i < 0) return new VenueError(400, -1102, 'Mandatory parameter signature was not sent.');
    const payload = raw.slice(0, i);
    const sig = decodeURIComponent(raw.slice(i + '&signature='.length));
    const want = createHmac('sha256', this.o.apiSecret).update(payload).digest('hex');
    if (sig.toLowerCase() !== want) {
      this.stats.badSignatures += 1;
      return new VenueError(400, -1022, 'Signature for this request is not valid.');
    }
    const ts = Number(p.timestamp);
    const rw = Number(p.recvWindow ?? 5000);
    if (!(ts < t + 1000 && t - ts <= rw)) {
      this.stats.badTimestamps += 1;
      return new VenueError(400, -1021, 'Timestamp for this request is outside of the recvWindow.');
    }
    return null;
  }

  private route(key: string, p: Record<string, string>): unknown {
    const e = this.engine;
    switch (key) {
      case 'GET /api/v3/time':
        return { serverTime: this.now() };
      case 'GET /api/v3/exchangeInfo':
        return this.exchangeInfo();
      case 'GET /api/v3/ticker/bookTicker': {
        const b = e.bestBid();
        const a = e.bestAsk();
        return {
          symbol: this.symbol,
          bidPrice: (b * 0.01).toFixed(8),
          bidQty: (this.source.bids.get(b) ?? 0).toFixed(8),
          askPrice: (a * 0.01).toFixed(8),
          askQty: (this.source.asks.get(a) ?? 0).toFixed(8),
        };
      }
      case 'POST /api/v3/order':
        return e.place(p);
      case 'DELETE /api/v3/order':
        return e.cancel(p);
      case 'POST /api/v3/order/cancelReplace':
        return e.cancelReplace(p);
      case 'DELETE /api/v3/openOrders':
        return e.cancelAll(p.symbol ?? '');
      case 'GET /api/v3/openOrders':
        return e.openOrders();
      case 'GET /api/v3/account':
        return { balances: e.balances() };
      case 'GET /api/v3/order':
        return e.getOrder({
          orderId: p.orderId ? Number(p.orderId) : undefined,
          origClientOrderId: p.origClientOrderId,
        });
      case 'GET /api/v3/myTrades':
        return e.myTrades(Number(p.orderId));
      default:
        throw new VenueError(404, -1000, 'unknown endpoint');
    }
  }

  exchangeInfo(): unknown {
    return {
      timezone: 'UTC',
      serverTime: this.now(),
      rateLimits: [
        { rateLimitType: 'REQUEST_WEIGHT', interval: 'MINUTE', intervalNum: 1, limit: this.o.weightPerMinute ?? 6_000 },
        { rateLimitType: 'ORDERS', interval: 'SECOND', intervalNum: 10, limit: this.o.ordersPer10s ?? 100 },
        { rateLimitType: 'ORDERS', interval: 'DAY', intervalNum: 1, limit: this.o.ordersPerDay ?? 200_000 },
        { rateLimitType: 'RAW_REQUESTS', interval: 'MINUTE', intervalNum: 5, limit: 61_000 },
      ],
      symbols: [
        {
          symbol: this.symbol,
          status: 'TRADING',
          baseAsset: 'BTC',
          quoteAsset: 'USDT',
          orderTypes: ['LIMIT', 'LIMIT_MAKER', 'MARKET', 'STOP_LOSS_LIMIT', 'TAKE_PROFIT_LIMIT'],
          cancelReplaceAllowed: true,
          filters: [
            {
              filterType: 'PRICE_FILTER',
              minPrice: '0.01000000',
              maxPrice: '1000000.00000000',
              tickSize: '0.01000000',
            },
            { filterType: 'LOT_SIZE', minQty: '0.00001000', maxQty: '9000.00000000', stepSize: '0.00001000' },
            { filterType: 'MARKET_LOT_SIZE', minQty: '0.00000000', maxQty: '100.00000000', stepSize: '0.00000000' },
            {
              filterType: 'NOTIONAL',
              minNotional: '5.00000000',
              applyMinToMarket: true,
              maxNotional: '9000000.00000000',
              applyMaxToMarket: false,
              avgPriceMins: 5,
            },
          ],
        },
      ],
    };
  }

  // --- WebSocket API -----------------------------------------------------------

  private onWsText(c: WsConnection, text: string): void {
    let req: { id?: string; method?: string; params?: Record<string, string | number> };
    try {
      req = JSON.parse(text) as typeof req;
    } catch {
      c.send(JSON.stringify({ id: null, status: 400, error: { code: -1000, msg: 'not JSON' } }));
      return;
    }
    const reply = (status: number, result: unknown, error?: { code: number; msg: string }): void =>
      c.send(JSON.stringify(error ? { id: req.id, status, error } : { id: req.id, status, result }));
    if (req.method === 'ping') return reply(200, {});
    if (req.method === 'userDataStream.subscribe.signature') {
      const p = req.params ?? {};
      if (p.apiKey !== this.o.apiKey)
        return reply(401, null, { code: -2015, msg: 'Invalid API-key, IP, or permissions for action.' });
      const payload = Object.keys(p)
        .filter((k) => k !== 'signature')
        .sort()
        .map((k) => `${k}=${String(p[k])}`)
        .join('&');
      const want = createHmac('sha256', this.o.apiSecret).update(payload).digest('hex');
      if (String(p.signature).toLowerCase() !== want) {
        this.stats.badSignatures += 1;
        return reply(400, null, { code: -1022, msg: 'Signature for this request is not valid.' });
      }
      const t = this.now();
      const ts = Number(p.timestamp);
      if (!(ts < t + 1000 && t - ts <= Number(p.recvWindow ?? 5000))) {
        return reply(400, null, { code: -1021, msg: 'Timestamp for this request is outside of the recvWindow.' });
      }
      const id = this.subSeq++;
      this.subscribed.set(c, id);
      return reply(200, { subscriptionId: id });
    }
    reply(400, null, { code: -1100, msg: `unknown method ${String(req.method)}` });
  }

  private push(ev: Record<string, unknown>): void {
    for (const [c, id] of this.subscribed) if (c.open) c.send(JSON.stringify({ subscriptionId: id, event: ev }));
  }
}
