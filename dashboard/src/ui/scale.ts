// Axis arithmetic for the canvas charts: data extents, round tick values, and labels.

export interface Extent {
  min: number;
  max: number;
}

// Min and max of the finite values; a flat or empty series gets a small band around it.
export function extent(values: Iterable<number | null>, include: number[] = []): Extent {
  let min = Infinity;
  let max = -Infinity;
  for (const v of values) {
    if (v === null || !Number.isFinite(v)) continue;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  for (const v of include) {
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (min === Infinity) return { min: 0, max: 1 };
  if (max - min < 1e-12) {
    const pad = Math.abs(min) > 0 ? Math.abs(min) * 1e-4 : 1;
    return { min: min - pad, max: max + pad };
  }
  return { min, max };
}

// About `count` round ticks (1, 2 or 5 times a power of ten) covering [min, max].
export function niceTicks(min: number, max: number, count = 4): number[] {
  if (!(max > min) || !Number.isFinite(min) || !Number.isFinite(max)) return [min];
  const raw = (max - min) / Math.max(1, count);
  const p = 10 ** Math.floor(Math.log10(raw));
  const f = raw / p;
  const step = (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * p; // the nearest of 1, 2, 5, 10
  const out: number[] = [];
  // Integer multiples of the step (no running sum, so no 0.6000000000000001), rounded to its decimals.
  const decimals = Math.max(0, -Math.floor(Math.log10(step)));
  for (let k = Math.ceil(min / step - 1e-9); k * step <= max + step * 1e-9; k++) {
    out.push(Number((k * step).toFixed(Math.min(12, decimals))) || 0);
  }
  return out;
}

// Enough decimals to tell neighbouring ticks apart.
export function tickLabel(v: number, ticks: number[]): string {
  const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : Math.abs(v) || 1;
  const decimals = Math.max(0, Math.min(8, -Math.floor(Math.log10(step) + 1e-9)));
  return v.toFixed(decimals);
}

export function timeLabel(ms: number): string {
  return new Date(ms).toISOString().slice(11, 19);
}

export function lerp(v: number, from: Extent, a: number, b: number): number {
  return a + ((v - from.min) / (from.max - from.min)) * (b - a);
}
