// The dashboard page: price with our quotes, inventory, PnL, regime and entropy, the health
// ladder and the kill switch, fed by /api/stream (contract 4). Served by the API on the same
// origin (strategy/ares/api/server.py); the bearer token for kill and resume is typed in and
// kept in this tab's session storage only.

import { DashboardClient } from '../api.ts';
import type { DashboardState, Health } from '../types.ts';
import { TimeChart, type Series } from './chart.ts';
import { History, sampleOf } from './history.ts';

const SPANS: Record<string, number> = { '5m': 300_000, '30m': 1_800_000, '2h': 7_200_000 };
const LADDER: { level: Health; label: string; icon: string; meaning: string }[] = [
  { level: 'green', label: 'Green', icon: '✓', meaning: 'quoting normally' },
  { level: 'amber', label: 'Amber', icon: '!', meaning: 'one alarm: spread ×1.5, size halved' },
  { level: 'red', label: 'Red', icon: '▲', meaning: 'quotes pulled, inventory unwound' },
  { level: 'stop', label: 'Stop', icon: '■', meaning: 'two reds today: killed until resumed' },
];
const ALARM_NAMES: Record<string, string> = {
  hmm_cusum: 'HMM log-loss CUSUM',
  hmm_pit: 'HMM calibration (PIT)',
  market_w1: 'Return distribution shift',
  fill_brier: 'Fill model (Brier)',
};

const $ = <T extends HTMLElement>(id: string): T => {
  const el = document.getElementById(id);
  if (!el) throw new Error(`#${id} missing`);
  return el as T;
};
const usd = (v: number | null): string => (v === null ? '-' : v.toFixed(2));
const btc = (v: number): string => v.toFixed(5);

export function start(): void {
  const client = (): DashboardClient => new DashboardClient('', sessionStorage.getItem('ares-token') ?? undefined);
  const history = new History();
  let span = SPANS['30m'];
  let latest: DashboardState | null = null;

  const price = new TimeChart($('chart-price'));
  const inv = new TimeChart($('chart-inventory'));
  const pnl = new TimeChart($('chart-pnl'));
  const regime = new TimeChart($('chart-regime'), 'stack');
  const entropy = new TimeChart($('chart-entropy'));

  for (const b of document.querySelectorAll<HTMLButtonElement>('[data-span]')) {
    b.addEventListener('click', () => {
      span = SPANS[b.dataset.span ?? ''] ?? span;
      for (const o of document.querySelectorAll('[data-span]')) o.setAttribute('aria-pressed', String(o === b));
      redraw();
    });
  }

  const tokenInput = $<HTMLInputElement>('token');
  tokenInput.value = sessionStorage.getItem('ares-token') ?? '';
  tokenInput.addEventListener('change', () => sessionStorage.setItem('ares-token', tokenInput.value.trim()));
  const say = (msg: string, bad = false): void => {
    const el = $('action-status');
    el.textContent = msg;
    el.classList.toggle('bad', bad);
  };
  $('kill').addEventListener('click', () => {
    const reason = prompt('Kill switch: cancel every quote and flatten the inventory. Reason?', 'dashboard');
    if (reason === null) return;
    client()
      .kill(reason || 'dashboard')
      .then(() => say('kill sent'))
      .catch((e: unknown) => say(`kill failed: ${String(e)}`, true));
  });
  $('resume').addEventListener('click', () => {
    if (!confirm('Resume trading after a kill or a health stop?')) return;
    client()
      .resume()
      .then(() => say('resume sent'))
      .catch((e: unknown) => say(`resume failed: ${String(e)}`, true));
  });

  function redraw(): void {
    const ss = history.samples(span);
    const t = ss.map((s) => s.t);
    const s = latest;
    price.set(
      {
        t,
        series: [
          { name: 'Microprice', color: '--neutral', values: ss.map((x) => x.micro) },
          { name: 'Our bid', color: '--series-1', values: ss.map((x) => x.quoteBid) },
          { name: 'Our ask', color: '--series-2', values: ss.map((x) => x.quoteAsk) },
        ],
      },
      'Microprice and our bid and ask quotes over time',
    );
    const q = s?.limits.q_max_btc;
    inv.set(
      {
        t,
        series: [{ name: 'Inventory', color: '--series-1', values: ss.map((x) => x.inventory), format: btc }],
        references: q
          ? [
              { value: q, label: '+q max' },
              { value: -q, label: '−q max' },
              { value: 0, label: '0' },
            ]
          : [],
      },
      'Inventory in BTC with the inventory cap',
    );
    pnl.set(
      {
        t,
        series: [{ name: 'PnL', color: '--series-1', values: ss.map((x) => x.pnl) }],
        references: [{ value: 0, label: '0' }],
      },
      'PnL after fees in USDT',
    );
    const K = s?.regime.pi.length ?? 3;
    const labels = s?.regime.labels ?? Array.from({ length: K }, (_, j) => `State ${j}`);
    const regimeSeries: Series[] = labels.map((name, j) => ({
      name,
      color: `--series-${j + 1}`,
      values: ss.map((x) => x.pi[j] ?? null),
      format: (v: number) => v.toFixed(2),
    }));
    regime.set({ t, series: regimeSeries, fixed: { min: 0, max: 1 } }, 'Regime probabilities, stacked');
    entropy.set(
      {
        t,
        series: [{ name: 'Entropy', color: '--series-1', values: ss.map((x) => x.entropy) }],
        fixed: { min: 0, max: 1 },
      },
      'Normalized regime entropy',
    );
  }

  function panels(s: DashboardState): void {
    $('symbol').textContent = s.symbol;
    $('params').textContent = s.params_version ?? 'no parameters';
    $('clock').textContent = new Date(s.ts_ms).toISOString().replace('T', ' ').slice(0, 19) + ' UTC';
    const risk = $('risk');
    risk.textContent = s.risk_state;
    risk.dataset.state = s.risk_state;
    $('v-micro').textContent = usd(s.book.microprice_usdt);
    $('v-bid').textContent = s.quotes.bid_btc > 0 ? `${usd(s.quotes.bid_usdt)} × ${btc(s.quotes.bid_btc)}` : '-';
    $('v-ask').textContent = s.quotes.ask_btc > 0 ? `${usd(s.quotes.ask_usdt)} × ${btc(s.quotes.ask_btc)}` : '-';
    $('v-reason').textContent = s.quotes.reason;
    $('v-inv').textContent = `${btc(s.inventory_btc)} BTC`;
    $('v-qmax').textContent = `cap ±${btc(s.limits.q_max_btc)}`;
    const p = s.pnl.realized_usdt + s.pnl.unrealized_usdt - s.pnl.fees_usdt;
    $('v-pnl').textContent = `${p >= 0 ? '+' : ''}${p.toFixed(2)} USDT`;
    $('v-pnl-detail').textContent =
      `realized ${s.pnl.realized_usdt.toFixed(2)} · unrealized ${s.pnl.unrealized_usdt.toFixed(2)} · ` +
      `fees ${s.pnl.fees_usdt.toFixed(2)} · drawdown ${(s.pnl.drawdown * 100).toFixed(2)} %`;
    $('v-entropy').textContent = s.regime.entropy.toFixed(2);

    // Health ladder: the current level marked; each step has an icon and a label, never color alone.
    const ladder = $('ladder');
    ladder.replaceChildren(
      ...LADDER.map((step) => {
        const li = document.createElement('li');
        li.dataset.level = step.level;
        li.classList.toggle('current', step.level === s.health);
        if (step.level === s.health) li.setAttribute('aria-current', 'step');
        li.innerHTML = `<span class="icon" aria-hidden="true">${step.icon}</span><b>${step.label}</b><span>${step.meaning}</span>`;
        return li;
      }),
    );
    const alarms = $('alarms');
    const names = Object.keys(s.alarms);
    alarms.replaceChildren(
      ...(names.length ? names : ['none reported yet']).map((k) => {
        const li = document.createElement('li');
        const on = s.alarms[k] === true;
        li.className = on ? 'on' : '';
        li.textContent = `${on ? '▲ alarm' : '✓ ok'} · ${ALARM_NAMES[k] ?? k}`;
        return li;
      }),
    );
    $('reds').textContent = `${s.reds_today} red${s.reds_today === 1 ? '' : 's'} today (the second stops trading)`;

    // Working quotes and counters: the table view of what the charts show.
    const rows = $('orders');
    rows.replaceChildren(
      ...s.orders.map((o) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `<td>${o.side}</td><td>${o.price_usdt.toFixed(2)}</td><td>${o.remaining_btc.toFixed(5)}</td>`;
        return tr;
      }),
    );
    $('no-orders').hidden = s.orders.length > 0;
    const c = s.counters;
    $('counters').textContent =
      `decisions ${c.decisions} · fills ${c.fills} · rejects ${c.rejects} · reconciles ${c.reconciles} · ` +
      `missed heartbeats ${c.heartbeats_missed}`;
    $('shadow').textContent = s.shadow
      ? `${s.shadow.params_version}: ${s.shadow.decisions} decisions, ${s.shadow.fills} fills, inventory ` +
        `${btc(s.shadow.inventory_btc)} BTC, equity ${s.shadow.equity_usdt.toFixed(2)} USDT (paper)`
      : 'no shadow engine running';
  }

  let pending = false;
  const onState = (s: DashboardState): void => {
    latest = s;
    history.push(sampleOf(s));
    $('link').textContent = 'live';
    $('link').dataset.state = 'live';
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      pending = false;
      if (latest) panels(latest);
      redraw();
    });
  };

  // Reconnect forever, with backoff, if the stream drops.
  const connect = async (): Promise<void> => {
    for (let delay = 1000; ; delay = Math.min(30_000, delay * 2)) {
      const ac = new AbortController();
      let why = 'stream ended';
      try {
        await client().stream(onState, ac.signal);
      } catch (e) {
        why = String(e);
      }
      $('link').textContent = 'disconnected, retrying';
      $('link').title = why;
      $('link').dataset.state = 'down';
      await new Promise((r) => setTimeout(r, delay));
    }
  };
  void connect();
}

start();
