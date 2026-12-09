// Exact decimal arithmetic for prices and quantities. Binance speaks decimal
// strings; a float such as 0.1 + 0.2 would put an order off-tick and get it
// rejected (or, worse, rounded the wrong way). Values are held as a BigInt
// count of 10^-scale units, so every rounding below is exact.

export interface Dec {
  units: bigint; // value = units / 10^scale
  scale: number;
}

const DEC_RE = /^(-)?(\d+)(?:\.(\d+))?$/;

export function parseDec(s: string): Dec {
  const m = DEC_RE.exec(s.trim());
  if (!m) throw new Error(`not a decimal: ${JSON.stringify(s)}`);
  const frac = m[3] ?? '';
  const units = BigInt(m[2] + frac) * (m[1] ? -1n : 1n);
  return { units, scale: frac.length };
}

const pow10 = (n: number): bigint => 10n ** BigInt(n);

function align(a: Dec, b: Dec): [bigint, bigint, number] {
  const s = Math.max(a.scale, b.scale);
  return [a.units * pow10(s - a.scale), b.units * pow10(s - b.scale), s];
}

export function cmp(a: Dec, b: Dec): -1 | 0 | 1 {
  const [x, y] = align(a, b);
  return x < y ? -1 : x > y ? 1 : 0;
}

export function add(a: Dec, b: Dec): Dec {
  const [x, y, s] = align(a, b);
  return { units: x + y, scale: s };
}

export function sub(a: Dec, b: Dec): Dec {
  const [x, y, s] = align(a, b);
  return { units: x - y, scale: s };
}

export function mul(a: Dec, b: Dec): Dec {
  return { units: a.units * b.units, scale: a.scale + b.scale };
}

export const isZero = (a: Dec): boolean => a.units === 0n;
export const isNeg = (a: Dec): boolean => a.units < 0n;
export const neg = (a: Dec): Dec => ({ units: -a.units, scale: a.scale });

// Floor division of BigInts (BigInt `/` truncates toward zero).
function floorDiv(a: bigint, b: bigint): bigint {
  const q = a / b;
  return a % b !== 0n && a < 0n !== b < 0n ? q - 1n : q;
}

// Round to a multiple of `step` (step > 0), down (toward -inf) or up (toward +inf).
export function roundToStep(x: Dec, step: Dec, dir: 'down' | 'up'): Dec {
  if (step.units <= 0n) throw new Error('step must be positive');
  const [v, st, s] = align(x, step);
  let k = floorDiv(v, st);
  if (dir === 'up' && k * st !== v) k += 1n;
  return { units: k * st, scale: s };
}

export function isMultiple(x: Dec, step: Dec): boolean {
  const [v, st] = align(x, step);
  return v % st === 0n;
}

// Canonical string: no trailing zeros, no exponent; at least `minScale` decimals.
export function fmt(a: Dec, minScale = 0): string {
  let { units, scale } = a;
  if (scale < minScale) {
    units *= pow10(minScale - scale);
    scale = minScale;
  }
  while (scale > minScale && units % 10n === 0n) {
    units /= 10n;
    scale -= 1;
  }
  const negative = units < 0n;
  const digits = (negative ? -units : units).toString().padStart(scale + 1, '0');
  const body = scale > 0 ? `${digits.slice(0, -scale)}.${digits.slice(-scale)}` : digits;
  return negative ? `-${body}` : body;
}

// Number of decimals that `step` needs (e.g. "0.01000000" -> 2), used to print at the filter's precision.
export function stepDecimals(step: Dec): number {
  const s = fmt(step);
  const i = s.indexOf('.');
  return i < 0 ? 0 : s.length - i - 1;
}

export const dec = parseDec;
export const ZERO: Dec = { units: 0n, scale: 0 };
