// Dashboard API types (contract 4, docs/contracts/dashboard_state.schema.json).

export type Health = 'green' | 'amber' | 'red' | 'stop';
export type RiskState = 'ok' | 'pulled' | 'killed';

export interface WorkingOrder {
  side: 'BUY' | 'SELL';
  price_usdt: number;
  remaining_btc: number;
}

export interface ShadowSummary {
  params_version: string;
  decisions: number;
  fills: number;
  inventory_btc: number;
  equity_usdt: number;
}

export interface Counters {
  decisions: number;
  fills: number;
  rejects: number;
  reconciles: number;
  heartbeats_missed: number;
}

export interface DashboardState {
  v: 3;
  ts_ms: number;
  symbol: string;
  book: { bid_usdt: number | null; ask_usdt: number | null; microprice_usdt: number | null };
  quotes: { bid_usdt: number | null; bid_btc: number; ask_usdt: number | null; ask_btc: number; reason: string };
  inventory_btc: number;
  pnl: { realized_usdt: number; unrealized_usdt: number; fees_usdt: number; equity_usdt: number; drawdown: number };
  // One probability per regime of the active parameter file (K = 2 to 4), calmest first.
  regime: { pi: number[]; labels?: string[]; entropy: number };
  health: Health;
  risk_state: RiskState;
  limits: { q_max_btc: number; max_notional_usdt: number; daily_loss_usdt: number; max_drawdown: number };
  params_version: string | null;
  // v3 (M7): health monitors (true while alarming), reds in the UTC day, working quotes,
  // live-loop counters, and the shadow engine (candidate parameters on paper) or null.
  alarms: Record<string, boolean>;
  reds_today: number;
  orders: WorkingOrder[];
  counters: Counters;
  shadow: ShadowSummary | null;
}

export interface ParamsSummary {
  v: 2;
  version: string | null;
  symbol: string;
  fitted_on: { from: string; to: string } | null;
  validation: { report: string; dsr: number; pbo: number } | null;
  live_ready: boolean;
  refusal?: string;
}

const HEALTH = new Set(['green', 'amber', 'red', 'stop']);
const RISK = new Set(['ok', 'pulled', 'killed']);
const isNum = (x: unknown): x is number => typeof x === 'number' && Number.isFinite(x);
const isNumOrNull = (x: unknown): boolean => x === null || isNum(x);
const isObj = (x: unknown): x is Record<string, unknown> => typeof x === 'object' && x !== null && !Array.isArray(x);

// Structural check of a state body; returns the first problem or null.
export function checkState(x: unknown): string | null {
  if (!isObj(x)) return 'state must be an object';
  if (x.v !== 3) return 'v: unsupported version';
  if (!isNum(x.ts_ms) || typeof x.symbol !== 'string') return 'ts_ms/symbol invalid';
  const b = x.book;
  if (!isObj(b) || !isNumOrNull(b.bid_usdt) || !isNumOrNull(b.ask_usdt) || !isNumOrNull(b.microprice_usdt))
    return 'book invalid';
  const q = x.quotes;
  if (!isObj(q) || !isNumOrNull(q.bid_usdt) || !isNum(q.bid_btc) || !isNumOrNull(q.ask_usdt) || !isNum(q.ask_btc))
    return 'quotes invalid';
  if (!isNum(x.inventory_btc)) return 'inventory_btc invalid';
  const p = x.pnl;
  if (
    !isObj(p) ||
    !['realized_usdt', 'unrealized_usdt', 'fees_usdt', 'equity_usdt', 'drawdown'].every((k) => isNum(p[k]))
  )
    return 'pnl invalid';
  const r = x.regime;
  if (
    !isObj(r) ||
    !Array.isArray(r.pi) ||
    r.pi.length < 2 ||
    r.pi.length > 4 ||
    !r.pi.every(isNum) ||
    !isNum(r.entropy)
  )
    return 'regime invalid';
  if (
    r.labels !== undefined &&
    (!Array.isArray(r.labels) || r.labels.length !== r.pi.length || !r.labels.every((s) => typeof s === 'string'))
  )
    return 'regime labels invalid';
  if (typeof x.health !== 'string' || !HEALTH.has(x.health)) return 'health invalid';
  if (typeof x.risk_state !== 'string' || !RISK.has(x.risk_state)) return 'risk_state invalid';
  const l = x.limits;
  if (!isObj(l) || !['q_max_btc', 'max_notional_usdt', 'daily_loss_usdt', 'max_drawdown'].every((k) => isNum(l[k])))
    return 'limits invalid';
  if (x.params_version !== null && typeof x.params_version !== 'string') return 'params_version invalid';
  if (!isObj(x.alarms) || !Object.values(x.alarms).every((v) => typeof v === 'boolean')) return 'alarms invalid';
  if (!isNum(x.reds_today) || x.reds_today < 0) return 'reds_today invalid';
  if (
    !Array.isArray(x.orders) ||
    !x.orders.every(
      (o) => isObj(o) && (o.side === 'BUY' || o.side === 'SELL') && isNum(o.price_usdt) && isNum(o.remaining_btc),
    )
  )
    return 'orders invalid';
  const c = x.counters;
  if (!isObj(c) || !['decisions', 'fills', 'rejects', 'reconciles', 'heartbeats_missed'].every((k) => isNum(c[k])))
    return 'counters invalid';
  const sh = x.shadow;
  if (
    sh !== null &&
    (!isObj(sh) ||
      typeof sh.params_version !== 'string' ||
      !['decisions', 'fills', 'inventory_btc', 'equity_usdt'].every((k) => isNum(sh[k])))
  )
    return 'shadow invalid';
  return null;
}
