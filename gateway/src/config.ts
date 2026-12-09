// Gateway configuration: operational numbers come from config/base.json
// (never literals in code); the command line can override them.

import { readFileSync } from 'node:fs';

export type Venue = 'mock' | 'testnet' | 'mainnet';

export interface BaseConfig {
  symbol: string;
  recorder: {
    flush_s: number;
    checkpoint_s: number;
    exit_if_silent_s: number;
    watchdog_s: number;
    backoff_min_s: number;
    backoff_max_s: number;
    snapshot_limit: number;
  };
  wire: { host: string; port: number; heartbeat_s: number; missed_heartbeats: number };
  gateway: GatewayConfig;
}

// Order execution (M6); config/base.json "gateway", validated against config/schema.json by Python too.
export interface GatewayConfig {
  recv_window_ms: number;
  request_timeout_s: number;
  rate_soft_fraction: number;
  rate_cancel_fraction: number;
  user_data_ping_s: number;
  user_data_timeout_s: number;
  reconcile_ack_timeout_s: number;
  backoff_min_s: number;
  backoff_max_s: number;
}

const GATEWAY_KEYS: (keyof GatewayConfig)[] = [
  'recv_window_ms',
  'request_timeout_s',
  'rate_soft_fraction',
  'rate_cancel_fraction',
  'user_data_ping_s',
  'user_data_timeout_s',
  'reconcile_ack_timeout_s',
  'backoff_min_s',
  'backoff_max_s',
];

export const BASE_CONFIG_URL = new URL('../../config/base.json', import.meta.url);

export function loadBaseConfig(url: URL = BASE_CONFIG_URL): BaseConfig {
  const doc = JSON.parse(readFileSync(url, 'utf8')) as Partial<BaseConfig>;
  const r = doc.recorder;
  const w = doc.wire;
  const pos = (x: unknown): boolean => typeof x === 'number' && Number.isFinite(x) && x >= 0;
  if (!doc.symbol || !r || !w) throw new Error('config/base.json: symbol, recorder and wire are required');
  for (const [k, v] of Object.entries(r)) if (!pos(v)) throw new Error(`config/base.json: recorder.${k} invalid`);
  if (!pos(w.port) || !pos(w.heartbeat_s) || !pos(w.missed_heartbeats))
    throw new Error('config/base.json: wire invalid');
  const g = doc.gateway;
  if (!g) throw new Error('config/base.json: gateway is required');
  for (const k of GATEWAY_KEYS) {
    const v = g[k];
    if (typeof v !== 'number' || !Number.isFinite(v) || v <= 0)
      throw new Error(`config/base.json: gateway.${k} invalid`);
  }
  if (g.rate_soft_fraction > g.rate_cancel_fraction || g.rate_cancel_fraction > 1) {
    throw new Error('config/base.json: need gateway.rate_soft_fraction <= rate_cancel_fraction <= 1');
  }
  return doc as BaseConfig;
}

export interface RecordConfig {
  venue: Venue;
  symbol: string;
  outDir: string;
  durationS: number | null;
  flushS: number; // gzip sync-flush interval
  checkpointS: number; // REST checkpoint interval; 0 disables
  exitIfSilentS: number; // live only: exit (for the supervisor to restart) after this long without depth; 0 disables
  watchdogS: number;
  backoffMinS: number;
  backoffMaxS: number;
  snapshotLimit: number;
  fast: boolean; // mock only: run without real-time pacing
  seed: number; // mock only
  startMs: number | null; // mock only: simulated start time
  dropSteps: number[]; // mock only: depth events to drop, to inject gaps
}

export function argValue(argv: string[], name: string): string | undefined {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
}

export function parseRecordArgs(
  argv: string[],
  base: BaseConfig = loadBaseConfig(),
  env: NodeJS.ProcessEnv = process.env,
): RecordConfig {
  const num = (name: string, fallback: number): number => {
    const v = argValue(argv, name);
    if (v === undefined) return fallback;
    const n = Number(v);
    if (!Number.isFinite(n)) throw new Error(`--${name} must be a number, got ${v}`);
    return n;
  };
  const venue = (argValue(argv, 'venue') ?? env.ARES_MARKET_DATA ?? 'mock') as Venue;
  if (!['mock', 'testnet', 'mainnet'].includes(venue)) throw new Error(`unknown venue: ${venue}`);
  const duration = argValue(argv, 'duration-s');
  const start = argValue(argv, 'start-ms');
  const r = base.recorder;
  return {
    venue,
    symbol: (argValue(argv, 'symbol') ?? base.symbol).toUpperCase(),
    outDir: argValue(argv, 'out') ?? '../data/raw',
    durationS: duration ? Number(duration) : null,
    flushS: num('flush-s', r.flush_s),
    checkpointS: num('checkpoint-s', r.checkpoint_s),
    exitIfSilentS: num('exit-if-silent-s', r.exit_if_silent_s),
    watchdogS: r.watchdog_s,
    backoffMinS: r.backoff_min_s,
    backoffMaxS: r.backoff_max_s,
    snapshotLimit: r.snapshot_limit,
    fast: argv.includes('--fast'),
    seed: num('seed', 1),
    startMs: start ? Number(start) : null,
    dropSteps: (argValue(argv, 'drop-steps') ?? '').split(',').filter(Boolean).map(Number),
  };
}
