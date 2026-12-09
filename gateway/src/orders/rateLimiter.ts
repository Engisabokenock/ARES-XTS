// Exchange rate limits, enforced before a request is sent, never after.
//
// Binance counts request weight and orders in fixed windows (REQUEST_WEIGHT per
// minute, ORDERS per 10 s and per day, RAW_REQUESTS per 5 min; exact limits come
// from exchangeInfo.rateLimits). Every response carries the counts so far in
// headers such as X-MBX-USED-WEIGHT-1M and X-MBX-ORDER-COUNT-10S. The limiter
// keeps, per window, max(header count, local count) plus the cost of requests
// still in flight, and holds a request until it fits under a fraction of the
// limit:
//   - new orders and queries stop at gateway.rate_soft_fraction (0.8)
//   - cancels may go up to gateway.rate_cancel_fraction (0.95)
// so a burst of quoting can never use the headroom needed to pull those quotes.
// A 429 or 418 (Retry-After) stops every request until the ban lifts.

export type LimitKind = 'REQUEST_WEIGHT' | 'ORDERS' | 'RAW_REQUESTS';
export type Priority = 'cancel' | 'order' | 'query';

export interface RateLimitSpec {
  kind: LimitKind;
  intervalMs: number;
  limit: number;
}

export interface Cost {
  weight: number;
  orders: number; // counts toward ORDERS limits (new orders, cancel-replace)
}

interface Window {
  spec: RateLimitSpec;
  start: number; // window start, ms (aligned to the interval in exchange time)
  used: number; // max(header, local) count in this window
  inflight: number;
}

const UNIT_MS: Record<string, number> = { s: 1_000, m: 60_000, h: 3_600_000, d: 86_400_000 };
const LETTER: Record<string, string> = { SECOND: 's', MINUTE: 'm', HOUR: 'h', DAY: 'd' };

// From exchangeInfo.rateLimits entries: {rateLimitType, interval, intervalNum, limit}.
export function parseRateLimits(
  raw: { rateLimitType: string; interval: string; intervalNum: number; limit: number }[],
): RateLimitSpec[] {
  return raw
    .filter((r) => ['REQUEST_WEIGHT', 'ORDERS', 'RAW_REQUESTS'].includes(r.rateLimitType) && LETTER[r.interval])
    .map((r) => ({
      kind: r.rateLimitType as LimitKind,
      intervalMs: r.intervalNum * UNIT_MS[LETTER[r.interval]!]!,
      limit: r.limit,
    }));
}

// Binance spot defaults, used only until exchangeInfo has been read.
export const DEFAULT_LIMITS: RateLimitSpec[] = [
  { kind: 'REQUEST_WEIGHT', intervalMs: 60_000, limit: 6_000 },
  { kind: 'ORDERS', intervalMs: 10_000, limit: 100 },
  { kind: 'ORDERS', intervalMs: 86_400_000, limit: 200_000 },
  { kind: 'RAW_REQUESTS', intervalMs: 300_000, limit: 61_000 },
];

const HEADER_RE = /^x-mbx-(used-weight|order-count)-(\d+)([smhd])$/i;

export interface Ticket {
  readonly sentAt: number;
  done(headers?: Headers | Record<string, string>, status?: number): void;
}

export interface RateLimiterOptions {
  softFraction: number;
  cancelFraction: number;
  now?: () => number; // exchange time estimate, ms
  sleep?: (ms: number) => Promise<void>;
}

export class RateLimiter {
  private windows: Window[] = [];
  private bannedUntil = 0;
  private readonly now: () => number;
  private readonly sleep: (ms: number) => Promise<void>;
  // Counters for tests and the status line.
  readonly stats = { granted: 0, delayed: 0, delayMs: 0, banned: 0 };

  constructor(
    limits: RateLimitSpec[],
    private readonly o: RateLimiterOptions,
  ) {
    if (!(o.softFraction > 0 && o.softFraction <= o.cancelFraction && o.cancelFraction <= 1)) {
      throw new Error('rate limiter: need 0 < soft fraction <= cancel fraction <= 1');
    }
    this.now = o.now ?? Date.now;
    this.sleep = o.sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms)));
    this.setLimits(limits);
  }

  setLimits(limits: RateLimitSpec[]): void {
    const old = this.windows;
    this.windows = limits.map((spec) => {
      const prev = old.find((w) => w.spec.kind === spec.kind && w.spec.intervalMs === spec.intervalMs);
      return prev ? { ...prev, spec } : { spec, start: 0, used: 0, inflight: 0 };
    });
  }

  get limits(): RateLimitSpec[] {
    return this.windows.map((w) => w.spec);
  }

  private roll(w: Window, t: number): void {
    const start = Math.floor(t / w.spec.intervalMs) * w.spec.intervalMs;
    if (start !== w.start) {
      w.start = start;
      w.used = 0;
    }
  }

  private amount(w: Window, c: Cost): number {
    return w.spec.kind === 'ORDERS' ? c.orders : w.spec.kind === 'REQUEST_WEIGHT' ? c.weight : 1;
  }

  // Milliseconds to wait before a request of this cost and priority may go; 0 means now.
  delayFor(c: Cost, p: Priority, t: number = this.now()): number {
    if (t < this.bannedUntil) return this.bannedUntil - t;
    const frac = p === 'cancel' ? this.o.cancelFraction : this.o.softFraction;
    let wait = 0;
    for (const w of this.windows) {
      this.roll(w, t);
      const a = this.amount(w, c);
      if (a === 0) continue;
      const cap = Math.floor(frac * w.spec.limit);
      if (a > cap) throw new Error(`request cost ${a} exceeds ${w.spec.kind} cap ${cap}`);
      if (w.used + w.inflight + a > cap) {
        // In-flight requests may still return a lower header; wait at least a little, at most the window.
        const untilRoll = w.start + w.spec.intervalMs - t;
        wait = Math.max(wait, w.used + a > cap ? untilRoll : Math.min(untilRoll, 50));
      }
    }
    return wait;
  }

  // Resolves when the request may be sent; the ticket must be closed with the response headers.
  async acquire(c: Cost, p: Priority): Promise<Ticket> {
    for (;;) {
      const d = this.delayFor(c, p);
      if (d <= 0) break;
      this.stats.delayed += 1;
      this.stats.delayMs += d;
      await this.sleep(d + 1);
    }
    const t = this.now();
    for (const w of this.windows) {
      this.roll(w, t);
      w.inflight += this.amount(w, c);
    }
    this.stats.granted += 1;
    let closed = false;
    return {
      sentAt: t,
      done: (headers, status) => {
        if (closed) return;
        closed = true;
        const tr = this.now();
        for (const w of this.windows) {
          const a = this.amount(w, c);
          w.inflight = Math.max(0, w.inflight - a);
          this.roll(w, tr);
          // Count it locally if it was sent in this window (the header, when present, supersedes).
          if (Math.floor(t / w.spec.intervalMs) * w.spec.intervalMs === w.start) w.used += a;
        }
        if (headers) this.observe(headers, t);
        if (status === 429 || status === 418) this.penalize(headers, status);
      },
    };
  }

  // Header counts are authoritative for the window the request was sent in.
  observe(headers: Headers | Record<string, string>, sentAt: number = this.now()): void {
    const entries: [string, string][] = [];
    if (headers instanceof Headers) headers.forEach((value, name) => entries.push([name, value]));
    else entries.push(...Object.entries(headers));
    for (const [name, value] of entries) {
      const m = HEADER_RE.exec(name);
      if (!m) continue;
      const kind: LimitKind = m[1]!.toLowerCase() === 'used-weight' ? 'REQUEST_WEIGHT' : 'ORDERS';
      const intervalMs = Number(m[2]) * UNIT_MS[m[3]!.toLowerCase()]!;
      const n = Number(value);
      if (!Number.isFinite(n)) continue;
      const w = this.windows.find((x) => x.spec.kind === kind && x.spec.intervalMs === intervalMs);
      if (!w) continue; // a limit we were not told about: ignore rather than guess its size
      this.roll(w, this.now());
      const sentWindow = Math.floor(sentAt / intervalMs) * intervalMs;
      if (sentWindow === w.start) w.used = Math.max(w.used, n);
    }
  }

  // 429 (limit broken) or 418 (IP banned): stop everything until Retry-After.
  penalize(headers: Headers | Record<string, string> | undefined, status: number): void {
    const get = (k: string): string | undefined =>
      headers instanceof Headers ? (headers.get(k) ?? undefined) : (headers?.[k] ?? headers?.[k.toLowerCase()]);
    const ra = Number(get('Retry-After') ?? get('retry-after'));
    const ms = Number.isFinite(ra) && ra > 0 ? ra * 1000 : status === 418 ? 120_000 : 60_000;
    this.bannedUntil = Math.max(this.bannedUntil, this.now() + ms);
    this.stats.banned += 1;
  }

  // Current usage per window, for the status line and tests.
  usage(
    t: number = this.now(),
  ): { kind: LimitKind; intervalMs: number; used: number; inflight: number; limit: number }[] {
    return this.windows.map((w) => {
      this.roll(w, t);
      return {
        kind: w.spec.kind,
        intervalMs: w.spec.intervalMs,
        used: w.used,
        inflight: w.inflight,
        limit: w.spec.limit,
      };
    });
  }

  get banned(): boolean {
    return this.now() < this.bannedUntil;
  }
}
