// Contract 4 on the dashboard side, against a fake server that serves the contract fixture.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';
import { test } from 'node:test';

import { ApiError, DashboardClient } from '../api.ts';
import { checkState, type DashboardState } from '../types.ts';

const STATE = JSON.parse(
  readFileSync(new URL('../../../docs/contracts/dashboard_state.example.json', import.meta.url), 'utf8'),
) as DashboardState;
const TOKEN = 'test-token-0123456789';

function fakeServer(): Promise<{ server: Server; url: string; calls: string[] }> {
  const calls: string[] = [];
  const server = createServer((req, res) => {
    if (req.method === 'GET' && req.url === '/api/state') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(STATE));
    } else if (req.method === 'GET' && req.url === '/api/params') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(
        JSON.stringify({
          v: 1,
          version: 'x',
          symbol: 'BTCUSDT',
          fitted_on: null,
          validation: null,
          live_ready: false,
        }),
      );
    } else if (req.method === 'GET' && req.url === '/api/stream') {
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      let n = 0;
      const t = setInterval(() => {
        res.write(`event: state\ndata: ${JSON.stringify({ ...STATE, ts_ms: STATE.ts_ms + n++ })}\n\n`);
      }, 10);
      req.on('close', () => clearInterval(t));
    } else if (req.method === 'POST' && (req.url === '/api/kill' || req.url === '/api/resume')) {
      if (req.headers.authorization !== `Bearer ${TOKEN}`) {
        res.writeHead(401).end();
        return;
      }
      calls.push(req.url);
      res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"ok":true}');
    } else {
      res.writeHead(404).end();
    }
  });
  return new Promise((resolve) =>
    server.listen(0, '127.0.0.1', () => {
      const { port } = server.address() as AddressInfo;
      resolve({ server, url: `http://127.0.0.1:${port}`, calls });
    }),
  );
}

test('the contract fixture passes the structural check; broken bodies do not', () => {
  assert.equal(checkState(STATE), null);
  assert.notEqual(checkState({ ...STATE, health: 'purple' }), null);
  assert.notEqual(checkState({ ...STATE, regime: { pi: [1], entropy: 0 } }), null);
  assert.notEqual(checkState({ ...STATE, regime: { pi: [0.2, 0.2, 0.2, 0.2, 0.2], entropy: 1 } }), null);
  assert.notEqual(checkState({ ...STATE, regime: { pi: [0.5, 0.5], labels: ['calm'], entropy: 1 } }), null);
  assert.notEqual(checkState({ ...STATE, v: 1 }), null);
  assert.notEqual(checkState({ ...STATE, v: 2 }), null);
  // v3 fields.
  assert.notEqual(checkState({ ...STATE, alarms: { hmm_cusum: 'yes' } }), null);
  assert.notEqual(checkState({ ...STATE, reds_today: -1 }), null);
  assert.notEqual(checkState({ ...STATE, orders: [{ side: 'HOLD', price_usdt: 1, remaining_btc: 1 }] }), null);
  assert.notEqual(checkState({ ...STATE, counters: { decisions: 1 } }), null);
  assert.notEqual(checkState({ ...STATE, shadow: { params_version: 'x' } }), null);
  assert.equal(checkState({ ...STATE, shadow: null, orders: [], alarms: {} }), null);
  // Any regime count a parameter file may carry (2 to 4) is accepted.
  assert.equal(checkState({ ...STATE, regime: { pi: [0.9, 0.1], labels: ['calm', 'violent'], entropy: 0.47 } }), null);
  assert.equal(checkState({ ...STATE, regime: { pi: [0.7, 0.1, 0.1, 0.1], entropy: 0.68 } }), null);
});

test('state, params, stream, kill and resume', async () => {
  const { server, url, calls } = await fakeServer();
  try {
    const c = new DashboardClient(url, TOKEN);
    assert.deepEqual(await c.state(), STATE);
    assert.equal((await c.params()).live_ready, false);
    const got: DashboardState[] = [];
    const ac = new AbortController();
    await c.stream((s) => {
      got.push(s);
      if (got.length === 3) ac.abort();
    }, ac.signal);
    assert.deepEqual(
      got.map((s) => s.ts_ms - STATE.ts_ms),
      [0, 1, 2],
    );
    await c.kill('test');
    await c.resume();
    assert.deepEqual(calls, ['/api/kill', '/api/resume']);
    await assert.rejects(
      new DashboardClient(url, 'wrong-token-0123456789').kill('x'),
      (e: ApiError) => e.status === 401,
    );
    await assert.rejects(new DashboardClient(url).resume(), (e: ApiError) => e.status === 401);
  } finally {
    server.closeAllConnections();
    server.close();
  }
});
