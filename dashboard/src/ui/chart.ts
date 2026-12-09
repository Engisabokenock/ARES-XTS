// One canvas time-series chart: lines (2px, gaps where a value is missing) or a stacked area
// of shares (regime probabilities, 2px surface gaps between bands), recessive grid and axes,
// dashed reference lines, end labels in text ink, and a crosshair with a tooltip on hover.
// Colors come from CSS custom properties, so the light and dark themes swap in style.css.

import { extent, lerp, niceTicks, tickLabel, timeLabel, type Extent } from './scale.ts';

export interface Series {
  name: string;
  color: string; // a CSS custom property, e.g. '--series-1'
  values: (number | null)[];
  format?: (v: number) => string;
}

export interface Reference {
  value: number;
  label: string;
}

export interface ChartData {
  t: number[];
  series: Series[];
  references?: Reference[];
  fixed?: Extent; // a fixed value axis (shares: 0..1)
}

const PAD = { left: 64, top: 10, bottom: 22 };
// The right margin fits the widest end or reference label, within these bounds.
const RIGHT_MIN = 40;
const RIGHT_MAX_FRACTION = 0.4;

export class TimeChart {
  private readonly canvas: HTMLCanvasElement;
  private readonly tip: HTMLDivElement;
  private data: ChartData = { t: [], series: [] };
  private hoverX: number | null = null;
  private digits = 2; // decimals for values without their own format, from the tick step

  constructor(
    private readonly host: HTMLElement,
    private readonly mode: 'line' | 'stack' = 'line',
  ) {
    this.canvas = document.createElement('canvas');
    this.canvas.setAttribute('role', 'img');
    this.tip = document.createElement('div');
    this.tip.className = 'tip';
    this.tip.hidden = true;
    host.append(this.canvas, this.tip);
    this.canvas.addEventListener('pointermove', (e) => {
      this.hoverX = e.offsetX;
      this.draw();
    });
    this.canvas.addEventListener('pointerleave', () => {
      this.hoverX = null;
      this.tip.hidden = true;
      this.draw();
    });
    new ResizeObserver(() => this.draw()).observe(host);
  }

  set(data: ChartData, label: string): void {
    this.data = data;
    this.canvas.setAttribute('aria-label', label);
    this.draw();
  }

  private fmt(s: Series, v: number): string {
    return s.format ? s.format(v) : v.toFixed(this.digits);
  }

  private css(name: string): string {
    return getComputedStyle(this.host).getPropertyValue(name).trim() || '#888';
  }

  draw(): void {
    const dpr = window.devicePixelRatio || 1;
    const w = this.host.clientWidth;
    const h = this.host.clientHeight;
    if (w < 50 || h < 50) return;
    if (this.canvas.width !== Math.round(w * dpr) || this.canvas.height !== Math.round(h * dpr)) {
      this.canvas.width = Math.round(w * dpr);
      this.canvas.height = Math.round(h * dpr);
      this.canvas.style.width = `${w}px`;
      this.canvas.style.height = `${h}px`;
    }
    const g = this.canvas.getContext('2d');
    if (!g) return;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const { t, series } = this.data;
    const x0 = PAD.left;
    const y0 = h - PAD.bottom;
    const y1 = PAD.top;
    g.font = '11px system-ui, -apple-system, "Segoe UI", sans-serif';
    if (t.length < 2) {
      g.fillStyle = this.css('--text-secondary');
      g.textAlign = 'left';
      g.textBaseline = 'middle';
      g.fillText('waiting for data', x0, (y0 + y1) / 2);
      return;
    }
    const tx: Extent = { min: t[0], max: t[t.length - 1] };
    const refs = this.data.references ?? [];
    const ys: Extent =
      this.data.fixed ??
      extent(
        series.flatMap((s) => s.values),
        refs.map((r) => r.value),
      );
    const ticks = niceTicks(ys.min, ys.max, 4);
    const step = ticks.length > 1 ? Math.abs(ticks[1] - ticks[0]) : 1;
    this.digits = Math.max(2, Math.min(8, -Math.floor(Math.log10(step) + 1e-9)));

    // Size the right margin to the labels drawn there, so none is clipped.
    let widest = 0;
    for (const s of series) {
      const i = lastFinite(s.values);
      if (i >= 0) widest = Math.max(widest, g.measureText(`${s.name} ${this.fmt(s, s.values[i] ?? 0)}`).width + 18);
    }
    for (const r of refs) widest = Math.max(widest, g.measureText(r.label).width + 6);
    const right = Math.min(w * RIGHT_MAX_FRACTION, Math.max(RIGHT_MIN, Math.ceil(widest) + 8));
    const x1 = w - right;
    const X = (v: number): number => lerp(v, tx, x0, x1);
    const Y = (v: number): number => lerp(v, ys, y0, y1);

    // Grid and axes: hairlines, labels in secondary ink.
    g.strokeStyle = this.css('--grid');
    g.fillStyle = this.css('--text-secondary');
    g.lineWidth = 1;
    g.textAlign = 'right';
    g.textBaseline = 'middle';
    for (const v of ticks) {
      const y = Math.round(Y(v)) + 0.5;
      g.beginPath();
      g.moveTo(x0, y);
      g.lineTo(x1, y);
      g.stroke();
      g.fillText(tickLabel(v, ticks), x0 - 6, y);
    }
    g.textAlign = 'center';
    g.textBaseline = 'top';
    for (const v of niceTicks(tx.min, tx.max, Math.max(2, Math.floor((x1 - x0) / 110)))) {
      // A time label that would run past the plot's edges would collide with the value axis
      // labels on the left or the end labels on the right: leave it out.
      const half = g.measureText(timeLabel(v)).width / 2;
      if (X(v) - half < x0 || X(v) + half > x1) continue;
      g.fillText(timeLabel(v), X(v), y0 + 6);
    }
    g.strokeStyle = this.css('--axis');
    g.beginPath();
    g.moveTo(x0, Math.round(y0) + 0.5);
    g.lineTo(x1, Math.round(y0) + 0.5);
    g.stroke();

    // Reference lines: dashed, labelled at the right in secondary ink.
    g.setLineDash([4, 4]);
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    for (const r of refs) {
      const y = Y(r.value);
      g.strokeStyle = this.css('--axis');
      g.beginPath();
      g.moveTo(x0, y);
      g.lineTo(x1, y);
      g.stroke();
      g.fillText(r.label, x1 + 6, y);
    }
    g.setLineDash([]);

    if (this.mode === 'stack') this.drawStack(g, t, series, X, Y, y0);
    else this.drawLines(g, t, series, X, Y);
    this.drawHover(g, t, series, X, x0, x1, y0, y1);
  }

  private drawLines(
    g: CanvasRenderingContext2D,
    t: number[],
    series: Series[],
    X: (v: number) => number,
    Y: (v: number) => number,
  ): void {
    g.lineWidth = 2;
    g.lineJoin = 'round';
    const labels: { y: number; text: string; color: string }[] = [];
    for (const s of series) {
      const color = this.css(s.color);
      g.strokeStyle = color;
      g.beginPath();
      let pen = false;
      for (let i = 0; i < t.length; i++) {
        const v = s.values[i];
        if (v === null || v === undefined || !Number.isFinite(v)) {
          pen = false;
          continue;
        }
        if (pen) g.lineTo(X(t[i]), Y(v));
        else g.moveTo(X(t[i]), Y(v));
        pen = true;
      }
      g.stroke();
      const lastIdx = lastFinite(s.values);
      if (lastIdx >= 0) {
        const v = s.values[lastIdx] ?? 0;
        labels.push({ y: Y(v), text: `${s.name} ${this.fmt(s, v)}`, color });
      }
    }
    this.endLabels(g, labels, X(t[t.length - 1]));
  }

  private drawStack(
    g: CanvasRenderingContext2D,
    t: number[],
    series: Series[],
    X: (v: number) => number,
    Y: (v: number) => number,
    y0: number,
  ): void {
    const base = new Array<number>(t.length).fill(0);
    const labels: { y: number; text: string; color: string }[] = [];
    const surface = this.css('--surface-1');
    for (const s of series) {
      const top = base.map((b, i) => b + (s.values[i] ?? 0));
      const color = this.css(s.color);
      g.fillStyle = color;
      g.beginPath();
      g.moveTo(X(t[0]), Y(top[0]));
      for (let i = 1; i < t.length; i++) g.lineTo(X(t[i]), Y(top[i]));
      for (let i = t.length - 1; i >= 0; i--) g.lineTo(X(t[i]), base[i] > 0 ? Y(base[i]) : y0);
      g.closePath();
      g.fill();
      // 2px surface gap on the band's upper edge separates neighbouring bands.
      g.strokeStyle = surface;
      g.lineWidth = 2;
      g.beginPath();
      for (let i = 0; i < t.length; i++) {
        if (i === 0) g.moveTo(X(t[i]), Y(top[i]));
        else g.lineTo(X(t[i]), Y(top[i]));
      }
      g.stroke();
      const n = t.length - 1;
      const v = s.values[n] ?? 0;
      labels.push({ y: Y(base[n] + v / 2), text: `${s.name} ${this.fmt(s, v)}`, color });
      for (let i = 0; i < t.length; i++) base[i] = top[i];
    }
    this.endLabels(g, labels, X(t[t.length - 1]));
  }

  // Labels at the right edge, nudged apart so they never overlap; a short colored tick
  // beside each carries the identity, the text stays in primary ink.
  private endLabels(
    g: CanvasRenderingContext2D,
    labels: { y: number; text: string; color: string }[],
    x: number,
  ): void {
    labels.sort((a, b) => a.y - b.y);
    for (let i = 1; i < labels.length; i++) {
      if (labels[i].y - labels[i - 1].y < 13) labels[i].y = labels[i - 1].y + 13;
    }
    g.textAlign = 'left';
    g.textBaseline = 'middle';
    for (const l of labels) {
      g.fillStyle = l.color;
      g.fillRect(x + 6, l.y - 1, 8, 2);
      g.fillStyle = this.css('--text-primary');
      g.fillText(l.text, x + 18, l.y);
    }
  }

  private drawHover(
    g: CanvasRenderingContext2D,
    t: number[],
    series: Series[],
    X: (v: number) => number,
    x0: number,
    x1: number,
    y0: number,
    y1: number,
  ): void {
    if (this.hoverX === null || this.hoverX < x0 || this.hoverX > x1) {
      this.tip.hidden = true;
      return;
    }
    // Nearest sample to the pointer (binary search on time).
    const target = t[0] + ((this.hoverX - x0) / (x1 - x0)) * (t[t.length - 1] - t[0]);
    let lo = 0;
    let hi = t.length - 1;
    while (hi - lo > 1) {
      const mid = (lo + hi) >> 1;
      if (t[mid] < target) lo = mid;
      else hi = mid;
    }
    const i = Math.abs(t[lo] - target) <= Math.abs(t[hi] - target) ? lo : hi;
    const x = Math.round(X(t[i])) + 0.5;
    g.strokeStyle = this.css('--axis');
    g.lineWidth = 1;
    g.beginPath();
    g.moveTo(x, y1);
    g.lineTo(x, y0);
    g.stroke();
    const rows = series
      .map((s) => {
        const v = s.values[i];
        const text = v === null || v === undefined ? '-' : this.fmt(s, v);
        return `<div><span class="key" style="background:var(${s.color})"></span>${esc(s.name)}<b>${esc(text)}</b></div>`;
      })
      .join('');
    this.tip.innerHTML = `<div class="when">${timeLabel(t[i])}</div>${rows}`;
    this.tip.hidden = false;
    const left = x + 12 + this.tip.offsetWidth > this.host.clientWidth ? x - 12 - this.tip.offsetWidth : x + 12;
    this.tip.style.left = `${left}px`;
    this.tip.style.top = `${y1}px`;
  }
}

function lastFinite(v: (number | null)[]): number {
  for (let i = v.length - 1; i >= 0; i--) {
    const x = v[i];
    if (x !== null && x !== undefined && Number.isFinite(x)) return i;
  }
  return -1;
}

function esc(s: string): string {
  return s.replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`);
}
