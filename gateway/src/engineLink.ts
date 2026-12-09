// TCP link to the engine (contract 2). The gateway listens on localhost; the
// engine connects. Rules enforced here:
//   - every message in or out is validated against the protocol
//   - clientIds are idempotent: a repeated place (or replace) is forwarded once, never twice
//   - the gateway never invents an order: only engine messages reach onOrder
//   - heartbeats both ways; after `missedHeartbeats` silent intervals the
//     gateway calls onEngineLost (cancel everything) once per silence
//     (orders/heartbeat.ts holds the rule)

import { createServer, type Server, type Socket } from 'node:net';

import { HeartbeatMonitor } from './orders/heartbeat.ts';
import { decode, encode, monoNs, ProtocolError, type WireMessage } from './protocol.ts';

export type EngineOrder = Extract<
  WireMessage,
  { type: 'place' | 'replace' | 'cancel' | 'cancel_all' | 'market' | 'reconcile_ack' }
>;
const ENGINE_ORDER_TYPES = new Set(['place', 'replace', 'cancel', 'cancel_all', 'market', 'reconcile_ack']);

export interface LinkOptions {
  host: string;
  port: number;
  heartbeatMs: number;
  missedHeartbeats: number;
  onOrder: (msg: EngineOrder) => void;
  onEngineLost: (reason: string) => void;
  onProtocolError?: (err: string, line: string) => void;
  onConnect?: () => void;
  now?: () => number; // wall clock, ms
}

const LOOPBACK = new Set(['127.0.0.1', '::1', 'localhost']);

export class EngineLink {
  private server: Server | null = null;
  private socket: Socket | null = null;
  private buffer = '';
  private readonly heart: HeartbeatMonitor;
  private timer: ReturnType<typeof setInterval> | null = null;
  private readonly placed = new Set<string>();
  private readonly now: () => number;

  constructor(private readonly o: LinkOptions) {
    if (!LOOPBACK.has(o.host)) throw new Error('the engine link listens on localhost only');
    this.now = o.now ?? Date.now;
    this.heart = new HeartbeatMonitor({ intervalMs: o.heartbeatMs, missed: o.missedHeartbeats });
  }

  get connected(): boolean {
    return this.socket !== null;
  }

  start(): Promise<number> {
    return new Promise((resolve, reject) => {
      const server = createServer((sock) => this.accept(sock));
      server.once('error', reject);
      server.listen(this.o.port, this.o.host, () => {
        const addr = server.address();
        resolve(typeof addr === 'object' && addr ? addr.port : this.o.port);
      });
      this.server = server;
      this.timer = setInterval(() => this.tick(), this.o.heartbeatMs);
      this.timer.unref();
    });
  }

  async stop(): Promise<void> {
    if (this.timer) clearInterval(this.timer);
    this.socket?.destroy();
    this.socket = null;
    await new Promise<void>((resolve) => (this.server ? this.server.close(() => resolve()) : resolve()));
  }

  // Send to the engine, appending this hop's monotonic timestamp.
  send(msg: WireMessage): boolean {
    if (!this.socket) return false;
    const out = { ...msg, lat: [...msg.lat, monoNs()].slice(-16) } as WireMessage;
    this.socket.write(encode(out));
    return true;
  }

  private accept(sock: Socket): void {
    if (this.socket) {
      sock.destroy(); // one engine at a time
      return;
    }
    this.socket = sock;
    this.buffer = '';
    this.heart.beat(this.now());
    sock.setEncoding('utf8');
    sock.setNoDelay(true);
    sock.on('data', (chunk: string) => this.onData(chunk));
    sock.on('close', () => {
      if (this.socket === sock) {
        this.socket = null;
        this.signalLost('engine disconnected');
        this.heart.disarm();
      }
    });
    sock.on('error', () => sock.destroy());
    this.o.onConnect?.();
  }

  private onData(chunk: string): void {
    this.buffer += chunk;
    if (this.buffer.length > 1 << 20) {
      this.socket?.destroy();
      return;
    }
    let nl: number;
    while ((nl = this.buffer.indexOf('\n')) >= 0) {
      const line = this.buffer.slice(0, nl);
      this.buffer = this.buffer.slice(nl + 1);
      if (line.length > 0) this.onLine(line);
    }
  }

  private onLine(line: string): void {
    let msg: WireMessage;
    try {
      msg = decode(line);
    } catch (e) {
      this.o.onProtocolError?.(e instanceof ProtocolError ? e.message : String(e), line);
      return;
    }
    this.heart.beat(this.now());
    if (msg.type === 'heartbeat') return;
    if (msg.type === 'place' || msg.type === 'replace' || msg.type === 'market') {
      if (this.placed.has(msg.clientId)) return; // idempotent: already forwarded once
      this.placed.add(msg.clientId);
    }
    if (ENGINE_ORDER_TYPES.has(msg.type)) this.o.onOrder(msg as EngineOrder);
  }

  private tick(): void {
    if (!this.socket) return;
    const t = this.now();
    this.send({ v: 1, type: 'heartbeat', ts: t, rts: t, lat: [] });
    if (this.heart.check(t))
      this.o.onEngineLost(`no message from the engine for ${this.o.missedHeartbeats} heartbeats`);
  }

  // A socket close during a silence that already tripped does not signal twice.
  private signalLost(reason: string): void {
    if (!this.heart.armed || !this.heart.check(Number.POSITIVE_INFINITY)) return;
    this.o.onEngineLost(reason);
  }
}
