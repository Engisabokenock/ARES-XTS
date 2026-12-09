// Real-time order states and fills: Binance's user-data stream.
//
// Binance documents (at build time) the WebSocket API subscription; the old
// REST listen-key stream is no longer documented. One connection to the
// WebSocket API, then `userDataStream.subscribe.signature` (signed with the
// same key as REST orders, no session logon needed). Events come either bare
// or wrapped as {subscriptionId, event}; both are accepted.
//
// Liveness: the stream is silent when nothing trades, so silence alone proves
// nothing. Every user_data_ping_s an application `ping` request is sent; if no
// frame at all arrives within user_data_timeout_s after it, the connection is
// declared dead and replaced. Every time a subscription becomes active
// (first time and after any reconnect) `onSubscribed` fires: events may have
// been missed, so the gateway must reconcile.

import { type Signer, signWsParams } from './signing.ts';
import type { ExecutionReport } from './orderTracker.ts';

export const WS_API: Record<'mainnet' | 'testnet', string> = {
  mainnet: 'wss://ws-api.binance.com:443/ws-api/v3',
  testnet: 'wss://ws-api.testnet.binance.vision/ws-api/v3',
};

export type UserEvent =
  | ExecutionReport
  | { e: 'outboundAccountPosition'; E: number; u: number; B: { a: string; f: string; l: string }[] }
  | { e: 'balanceUpdate'; E: number; a: string; d: string; T: number }
  | { e: 'eventStreamTerminated'; E: number }
  | { e: 'listenKeyExpired'; E: number }
  | { e: string; E: number; [k: string]: unknown };

export interface UserDataOptions {
  url: string;
  signer: Signer;
  serverNow: () => number; // exchange time, ms (for the signed subscribe)
  recvWindowMs: number;
  pingMs: number;
  timeoutMs: number;
  minBackoffMs: number;
  maxBackoffMs: number;
  onEvent: (ev: UserEvent) => void;
  onSubscribed: () => void;
  onDown?: (reason: string) => void;
  log?: (msg: string) => void;
  WebSocketImpl?: typeof WebSocket;
  now?: () => number;
}

type Pending = { method: string; at: number };

export class UserDataStream {
  private ws: WebSocket | null = null;
  private running = false;
  private attempt = 0;
  private nextId = 1;
  private readonly pending = new Map<string, Pending>();
  private lastFrame = 0;
  private lastPing = 0;
  private timer: ReturnType<typeof setInterval> | null = null;
  private retry: ReturnType<typeof setTimeout> | null = null;
  private subscribedFlag = false;
  private readonly WS: typeof WebSocket;
  private readonly now: () => number;
  readonly stats = { connects: 0, subscribes: 0, events: 0, deadLinks: 0, errors: 0 };

  constructor(private readonly o: UserDataOptions) {
    this.WS = o.WebSocketImpl ?? WebSocket;
    this.now = o.now ?? Date.now;
  }

  get subscribed(): boolean {
    return this.subscribedFlag;
  }

  start(): void {
    this.running = true;
    this.connect();
    this.timer = setInterval(() => this.tick(), Math.max(50, Math.min(1_000, this.o.timeoutMs / 4)));
    this.timer.unref?.();
  }

  stop(): void {
    this.running = false;
    if (this.timer) clearInterval(this.timer);
    if (this.retry) clearTimeout(this.retry);
    const ws = this.ws;
    this.ws = null;
    this.subscribedFlag = false;
    ws?.close();
  }

  // Drops the connection as if the network had failed (drills and tests); reconnects as usual.
  forceDisconnect(reason = 'forced disconnect'): void {
    const ws = this.ws;
    if (!ws) return;
    this.down(ws, reason);
    ws.close();
  }

  backoffMs(attempt: number): number {
    return Math.min(this.o.maxBackoffMs, this.o.minBackoffMs * 2 ** attempt);
  }

  private connect(): void {
    if (!this.running) return;
    const ws = new this.WS(this.o.url);
    this.ws = ws;
    this.lastFrame = this.now();
    this.stats.connects += 1;
    ws.onopen = () => {
      if (this.ws !== ws) return;
      this.lastFrame = this.now();
      this.request(
        ws,
        'userDataStream.subscribe.signature',
        {
          apiKey: this.o.signer.apiKey,
          recvWindow: this.o.recvWindowMs,
          timestamp: this.o.serverNow(),
        },
        true,
      );
    };
    ws.onmessage = (ev: MessageEvent) => {
      if (this.ws !== ws) return;
      this.lastFrame = this.now();
      this.onFrame(ws, String(ev.data));
    };
    let failed = false;
    ws.onerror = () => {
      // close() on a socket whose handshake failed fires `error` again: close once only.
      if (failed) return;
      failed = true;
      this.stats.errors += 1;
      if (ws.readyState === this.WS.OPEN) ws.close();
      else this.down(ws, 'connection failed');
    };
    ws.onclose = (ev: CloseEvent) => {
      if (this.ws === ws) this.down(ws, `closed: code ${ev.code}${ev.reason ? ` ${ev.reason}` : ''}`);
    };
  }

  private down(ws: WebSocket, reason: string): void {
    if (this.ws !== ws) return;
    this.ws = null;
    this.subscribedFlag = false;
    this.pending.clear();
    this.o.onDown?.(reason);
    this.o.log?.(`user data down: ${reason}`);
    if (!this.running) return;
    const delay = this.backoffMs(this.attempt++);
    this.retry = setTimeout(() => this.connect(), delay);
  }

  private request(ws: WebSocket, method: string, params?: Record<string, string | number>, signed = false): void {
    const id = `u${this.nextId++}`;
    const body: Record<string, unknown> = { id, method };
    if (params) body.params = signed ? signWsParams(this.o.signer, params) : params;
    this.pending.set(id, { method, at: this.now() });
    ws.send(JSON.stringify(body));
  }

  private onFrame(ws: WebSocket, data: string): void {
    let msg: Record<string, unknown>;
    try {
      msg = JSON.parse(data) as Record<string, unknown>;
    } catch {
      this.o.log?.('user data: frame is not JSON');
      return;
    }
    if (typeof msg.id === 'string' && this.pending.has(msg.id)) {
      const p = this.pending.get(msg.id)!;
      this.pending.delete(msg.id);
      if (msg.status !== 200) {
        const err = msg.error as { code?: number; msg?: string } | undefined;
        this.o.log?.(`user data: ${p.method} failed: ${err?.code ?? msg.status} ${err?.msg ?? ''}`);
        if (p.method.startsWith('userDataStream.subscribe')) {
          this.down(ws, `subscribe refused: ${err?.msg ?? msg.status}`);
          ws.close();
        }
        return;
      }
      if (p.method.startsWith('userDataStream.subscribe')) {
        this.subscribedFlag = true;
        this.attempt = 0;
        this.stats.subscribes += 1;
        this.o.onSubscribed();
      }
      return;
    }
    const ev = (typeof msg.event === 'object' && msg.event !== null ? msg.event : msg) as UserEvent;
    if (typeof ev.e !== 'string') return;
    this.stats.events += 1;
    if (ev.e === 'eventStreamTerminated' || ev.e === 'listenKeyExpired' || ev.e === 'serverShutdown') {
      this.down(ws, `stream ended: ${ev.e}`);
      ws.close();
      return;
    }
    this.o.onEvent(ev);
  }

  private tick(): void {
    const ws = this.ws;
    if (!ws || ws.readyState !== this.WS.OPEN) {
      // A socket that never opens is dead too.
      if (ws && this.now() - this.lastFrame > this.o.timeoutMs + this.o.pingMs) {
        this.stats.deadLinks += 1;
        this.down(ws, 'connect timed out');
        ws.close();
      }
      return;
    }
    const t = this.now();
    if (this.lastPing > this.lastFrame && t - this.lastPing > this.o.timeoutMs) {
      this.stats.deadLinks += 1;
      this.down(ws, `no frame within ${this.o.timeoutMs} ms of a ping`);
      ws.close();
      return;
    }
    if (t - this.lastFrame >= this.o.pingMs && t - this.lastPing >= this.o.pingMs) {
      this.lastPing = t;
      this.request(ws, 'ping');
    }
  }
}
