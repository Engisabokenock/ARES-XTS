// Test harness: a mock venue plus a fully assembled execution gateway, with a
// scripted engine that records every wire message and checks it against the contract.

import assert from 'node:assert/strict';

import type { GatewayConfig } from '../config.ts';
import type { EngineOrder } from '../engineLink.ts';
import { ExecutionGateway } from '../orders/executionGateway.ts';
import { HmacSigner } from '../orders/signing.ts';
import { MockVenue, type MockVenueOptions } from '../mock/venueServer.ts';
import { validateMessage, type WireMessage } from '../protocol.ts';

export const KEY = 'test-api-key';
export const SECRET = 'test-api-secret';

// Short timers so reconnects and timeouts happen within a test.
export const FAST: GatewayConfig = {
  recv_window_ms: 5000,
  request_timeout_s: 2,
  rate_soft_fraction: 0.8,
  rate_cancel_fraction: 0.95,
  user_data_ping_s: 0.2,
  user_data_timeout_s: 0.4,
  reconcile_ack_timeout_s: 0.3,
  backoff_min_s: 0.05,
  backoff_max_s: 0.2,
};

export class ScriptedEngine {
  readonly got: WireMessage[] = [];
  connected = true;
  // Which open orders it recognises when asked to reconcile; default: the ones it placed and still believes open.
  keep: ((orders: Extract<WireMessage, { type: 'reconcile' }>['orders']) => string[]) | null = null;
  gateway: ExecutionGateway | null = null;
  readonly live = new Set<string>();
  private seq = 0;

  receive = (m: WireMessage): boolean => {
    assert.equal(validateMessage(m), null, `gateway sent an invalid message: ${JSON.stringify(m)}`);
    if (!this.connected) return false;
    this.got.push(m);
    if (m.type === 'order_ack' && (m.status === 'NEW' || m.status === 'PARTIALLY_FILLED')) this.live.add(m.clientId);
    if (m.type === 'cancel_ack' || m.type === 'order_reject') this.live.delete(m.clientId);
    if (m.type === 'fill' && m.final) this.live.delete(m.clientId);
    if (m.type === 'reconcile') {
      const keep = this.keep ? this.keep(m.orders) : m.orders.map((o) => o.clientId).filter((c) => this.live.has(c));
      queueMicrotask(() => void this.gateway?.handle(this.msg({ type: 'reconcile_ack', keep })));
    }
    return true;
  };

  msg<T extends Omit<EngineOrder, 'v' | 'ts' | 'rts' | 'lat'>>(body: T): EngineOrder {
    const t = Date.now();
    const m = { v: 1, ts: t, rts: t, lat: [], ...body } as unknown as EngineOrder;
    assert.equal(validateMessage(m), null, JSON.stringify(m));
    return m;
  }

  id(prefix = 'q'): string {
    return `${prefix}-${Date.now()}-${++this.seq}`;
  }

  of<T extends WireMessage['type']>(type: T, clientId?: string): (WireMessage & { type: T })[] {
    return this.got.filter(
      (m) => m.type === type && (!clientId || ('clientId' in m && m.clientId === clientId)),
    ) as (WireMessage & {
      type: T;
    })[];
  }

  async until(pred: () => boolean, timeoutMs = 5_000, what = 'condition'): Promise<void> {
    const end = Date.now() + timeoutMs;
    while (!pred()) {
      if (Date.now() > end)
        throw new Error(`timed out waiting for ${what}; got ${JSON.stringify(this.got.slice(-8).map((m) => m.type))}`);
      await new Promise((r) => setTimeout(r, 5));
    }
  }
}

export async function startStack(
  venueOpts: Partial<MockVenueOptions> = {},
  cfg: Partial<GatewayConfig> = {},
  gwOpts: { cancelWhenBlind?: boolean } = {},
): Promise<{ venue: MockVenue; gw: ExecutionGateway; engine: ScriptedEngine; stop: () => Promise<void> }> {
  const venue = new MockVenue({ apiKey: KEY, apiSecret: SECRET, stepMs: 10, ...venueOpts });
  await venue.start();
  const engine = new ScriptedEngine();
  const gw = new ExecutionGateway({
    symbol: 'BTCUSDT',
    restUrl: venue.restUrl,
    wsUrl: venue.wsUrl,
    signer: new HmacSigner(KEY, SECRET),
    cfg: { ...FAST, ...cfg },
    toEngine: engine.receive,
    ...gwOpts,
  });
  engine.gateway = gw;
  await gw.start();
  return {
    venue,
    gw,
    engine,
    stop: async () => {
      await gw.stop(false);
      await venue.stop();
    },
  };
}

// A price strictly inside the current spread (queue position zero), or at the touch when the spread is one tick.
export function insidePrice(venue: MockVenue, side: 'BUY' | 'SELL'): string {
  const b = venue.engine.bestBid();
  const a = venue.engine.bestAsk();
  const t = side === 'BUY' ? (a - b > 1 ? b + 1 : b) : a - b > 1 ? a - 1 : a;
  return (t / 100).toFixed(2);
}

// A passive price `ticks` away from the touch: rests without filling soon.
export function deepPrice(venue: MockVenue, side: 'BUY' | 'SELL', ticks = 500): string {
  const t = side === 'BUY' ? venue.engine.bestBid() - ticks : venue.engine.bestAsk() + ticks;
  return (t / 100).toFixed(2);
}
