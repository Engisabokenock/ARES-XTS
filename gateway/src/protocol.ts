// Wire protocol, gateway <-> engine (contract 2, docs/contracts/wire.schema.json).
// validateMessage mirrors the JSON Schema rule for rule; both sides test against
// docs/contracts/wire_valid.jsonl and wire_invalid.jsonl.

export const PROTOCOL_VERSION = 1;

export type Level = [price: string, qty: string];
export type OrderSide = 'BUY' | 'SELL';

interface Base {
  v: 1;
  ts: number; // exchange time, ms
  rts: number; // gateway receive time, ms
  lat: number[]; // monotonic ns timestamps, one per hop
}

export type WireMessage =
  | (Base & { type: 'status'; connected: boolean; venue: string; symbol: string; message: string })
  | (Base & { type: 'snapshot' | 'depth'; bids: Level[]; asks: Level[]; lastUpdateId?: number })
  | (Base & { type: 'trade'; price: string; qty: string; side: 1 | -1 })
  | (Base & { type: 'order_ack'; clientId: string; exchangeId: string; status: OrderStatus })
  | (Base & {
      type: 'fill';
      clientId: string;
      qty: string;
      price: string;
      fee: string;
      feeAsset: string;
      final: boolean;
    })
  | (Base & { type: 'order_reject' | 'cancel_ack'; clientId: string; reason: string })
  | (Base & { type: 'place'; clientId: string; side: OrderSide; price: string; qty: string; postOnly: true })
  | (Base & { type: 'cancel'; clientId: string })
  | (Base & { type: 'cancel_all' })
  | (Base & { type: 'market'; clientId: string; side: OrderSide; qty: string })
  | (Base & { type: 'heartbeat' })
  | (Base & {
      type: 'replace';
      clientId: string;
      cancelClientId: string;
      side: OrderSide;
      price: string;
      qty: string;
      postOnly: true;
    })
  | (Base & { type: 'reconcile'; reason: string; orders: OpenOrder[]; balances: Balance[] })
  | (Base & { type: 'reconcile_ack'; keep: string[] });

// One open order on the exchange, as reported to the engine after a reconnect.
// clientId is whatever the exchange holds: orders placed by hand may not match CLIENT_ID.
export interface OpenOrder {
  clientId: string;
  exchangeId: string;
  side: OrderSide;
  price: string;
  qty: string;
  filled: string;
}

export interface Balance {
  asset: string;
  free: string;
  locked: string;
}

export type MessageType = WireMessage['type'];
export type OrderStatus = 'NEW' | 'PARTIALLY_FILLED' | 'FILLED' | 'CANCELED' | 'EXPIRED' | 'REJECTED';

const DECIMAL = /^\d+(\.\d+)?$/;
const POSITIVE = /^(?!0+(\.0+)?$)\d+(\.\d+)?$/;
const SIGNED = /^-?(?!0+(\.0+)?$)\d+(\.\d+)?$/;
const CLIENT_ID = /^[.A-Z:/a-z0-9_-]{1,36}$/;
const ORDER_STATUS = new Set(['NEW', 'PARTIALLY_FILLED', 'FILLED', 'CANCELED', 'EXPIRED', 'REJECTED']);

const COMMON = ['v', 'type', 'ts', 'rts', 'lat'];
// Fields each type may carry: required first, then optional.
const FIELDS: Record<MessageType, { required: string[]; optional?: string[] }> = {
  status: { required: ['connected', 'venue', 'symbol', 'message'] },
  snapshot: { required: ['bids', 'asks'], optional: ['lastUpdateId'] },
  depth: { required: ['bids', 'asks'], optional: ['lastUpdateId'] },
  trade: { required: ['price', 'qty', 'side'] },
  order_ack: { required: ['clientId', 'exchangeId', 'status'] },
  fill: { required: ['clientId', 'qty', 'price', 'fee', 'feeAsset', 'final'] },
  order_reject: { required: ['clientId', 'reason'] },
  cancel_ack: { required: ['clientId', 'reason'] },
  place: { required: ['clientId', 'side', 'price', 'qty', 'postOnly'] },
  cancel: { required: ['clientId'] },
  cancel_all: { required: [] },
  market: { required: ['clientId', 'side', 'qty'] },
  heartbeat: { required: [] },
  replace: { required: ['clientId', 'cancelClientId', 'side', 'price', 'qty', 'postOnly'] },
  reconcile: { required: ['reason', 'orders', 'balances'] },
  reconcile_ack: { required: ['keep'] },
};

const MAX_ITEMS = 1000;
const ORDER_KEYS = ['clientId', 'exchangeId', 'side', 'price', 'qty', 'filled'];
const BALANCE_KEYS = ['asset', 'free', 'locked'];

function exactKeys(x: unknown, keys: string[]): x is Record<string, unknown> {
  if (typeof x !== 'object' || x === null || Array.isArray(x)) return false;
  const k = Object.keys(x);
  return k.length === keys.length && keys.every((n) => n in x);
}

function openOrderOk(x: unknown): boolean {
  if (!exactKeys(x, ORDER_KEYS)) return false;
  return (
    typeof x.clientId === 'string' &&
    x.clientId.length >= 1 &&
    x.clientId.length <= 36 &&
    nonEmpty(x.exchangeId) &&
    (x.side === 'BUY' || x.side === 'SELL') &&
    isStr(x.price, POSITIVE) &&
    isStr(x.qty, POSITIVE) &&
    isStr(x.filled, DECIMAL)
  );
}

function balanceOk(x: unknown): boolean {
  return exactKeys(x, BALANCE_KEYS) && nonEmpty(x.asset) && isStr(x.free, DECIMAL) && isStr(x.locked, DECIMAL);
}

const isInt = (x: unknown, min = 0): boolean => typeof x === 'number' && Number.isInteger(x) && x >= min;
const isStr = (x: unknown, re: RegExp): boolean => typeof x === 'string' && re.test(x);
const nonEmpty = (x: unknown): boolean => typeof x === 'string' && x.length > 0;

function levelsOk(x: unknown): boolean {
  return (
    Array.isArray(x) &&
    x.every((l) => Array.isArray(l) && l.length === 2 && isStr(l[0], POSITIVE) && isStr(l[1], DECIMAL))
  );
}

// Returns the first broken rule, or null when the message is valid.
export function validateMessage(m: unknown): string | null {
  if (typeof m !== 'object' || m === null || Array.isArray(m)) return 'message must be an object';
  const o = m as Record<string, unknown>;
  if (o.v !== PROTOCOL_VERSION) return 'v: unsupported protocol version';
  if (typeof o.type !== 'string' || !(o.type in FIELDS)) return 'type: unknown message type';
  if (!isInt(o.ts)) return 'ts: must be a non-negative integer (ms)';
  if (!isInt(o.rts)) return 'rts: must be a non-negative integer (ms)';
  if (!Array.isArray(o.lat) || o.lat.length > 16 || !o.lat.every((x) => isInt(x))) {
    return 'lat: must be an array of at most 16 non-negative integers';
  }
  const spec = FIELDS[o.type as MessageType];
  const allowed = new Set([...COMMON, ...spec.required, ...(spec.optional ?? [])]);
  for (const k of Object.keys(o)) if (!allowed.has(k)) return `${k}: not allowed in ${o.type}`;
  for (const k of spec.required) if (!(k in o)) return `${k}: missing`;
  if ('clientId' in o && !isStr(o.clientId, CLIENT_ID)) return 'clientId: invalid';

  switch (o.type) {
    case 'status':
      if (typeof o.connected !== 'boolean') return 'connected: must be a boolean';
      if (!nonEmpty(o.venue) || !nonEmpty(o.symbol)) return 'venue/symbol: must be non-empty strings';
      if (typeof o.message !== 'string') return 'message: must be a string';
      break;
    case 'snapshot':
    case 'depth':
      if (!levelsOk(o.bids) || !levelsOk(o.asks)) return 'bids/asks: must be [price, qty] decimal strings';
      if ('lastUpdateId' in o && !isInt(o.lastUpdateId)) return 'lastUpdateId: must be a non-negative integer';
      break;
    case 'trade':
      if (!isStr(o.price, POSITIVE) || !isStr(o.qty, POSITIVE)) return 'price/qty: must be positive decimals';
      if (o.side !== 1 && o.side !== -1) return 'side: must be 1 or -1';
      break;
    case 'order_ack':
      if (!nonEmpty(o.exchangeId)) return 'exchangeId: must be a non-empty string';
      if (typeof o.status !== 'string' || !ORDER_STATUS.has(o.status)) return 'status: unknown order status';
      break;
    case 'fill':
      if (!isStr(o.qty, SIGNED)) return 'qty: must be a non-zero signed decimal';
      if (!isStr(o.price, POSITIVE)) return 'price: must be a positive decimal';
      if (!isStr(o.fee, DECIMAL)) return 'fee: must be a decimal';
      if (!nonEmpty(o.feeAsset)) return 'feeAsset: must be a non-empty string';
      if (typeof o.final !== 'boolean') return 'final: must be a boolean';
      break;
    case 'order_reject':
    case 'cancel_ack':
      if (typeof o.reason !== 'string') return 'reason: must be a string';
      break;
    case 'place':
      if (o.side !== 'BUY' && o.side !== 'SELL') return 'side: must be BUY or SELL';
      if (!isStr(o.price, POSITIVE) || !isStr(o.qty, POSITIVE)) return 'price/qty: must be positive decimals';
      if (o.postOnly !== true) return 'postOnly: quotes are always post-only';
      break;
    case 'replace':
      if (!isStr(o.cancelClientId, CLIENT_ID)) return 'cancelClientId: invalid';
      if (o.side !== 'BUY' && o.side !== 'SELL') return 'side: must be BUY or SELL';
      if (!isStr(o.price, POSITIVE) || !isStr(o.qty, POSITIVE)) return 'price/qty: must be positive decimals';
      if (o.postOnly !== true) return 'postOnly: quotes are always post-only';
      break;
    case 'reconcile':
      if (typeof o.reason !== 'string') return 'reason: must be a string';
      if (!Array.isArray(o.orders) || o.orders.length > MAX_ITEMS || !o.orders.every(openOrderOk)) {
        return 'orders: each must be {clientId, exchangeId, side, price, qty, filled}';
      }
      if (!Array.isArray(o.balances) || o.balances.length > MAX_ITEMS || !o.balances.every(balanceOk)) {
        return 'balances: each must be {asset, free, locked} with decimal strings';
      }
      break;
    case 'reconcile_ack':
      if (!Array.isArray(o.keep) || o.keep.length > MAX_ITEMS || !o.keep.every((k) => isStr(k, CLIENT_ID))) {
        return 'keep: must be an array of clientIds';
      }
      if (new Set(o.keep).size !== o.keep.length) return 'keep: clientIds must be unique';
      break;
    case 'market':
      if (o.side !== 'BUY' && o.side !== 'SELL') return 'side: must be BUY or SELL';
      if (!isStr(o.qty, POSITIVE)) return 'qty: must be a positive decimal';
      break;
    default:
      break;
  }
  return null;
}

export class ProtocolError extends Error {}

export function encode(m: WireMessage): string {
  const err = validateMessage(m);
  if (err) throw new ProtocolError(err);
  return JSON.stringify(m) + '\n';
}

export function decode(line: string): WireMessage {
  let parsed: unknown;
  try {
    parsed = JSON.parse(line);
  } catch (e) {
    throw new ProtocolError(`not JSON: ${String(e)}`);
  }
  const err = validateMessage(parsed);
  if (err) throw new ProtocolError(err);
  return parsed as WireMessage;
}

// Monotonic nanoseconds for the lat array (process.hrtime origin: safe as a Number for ~100 days of uptime).
export function monoNs(): number {
  return Number(process.hrtime.bigint());
}
