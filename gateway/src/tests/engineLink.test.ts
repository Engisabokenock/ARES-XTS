// The engine link: idempotent clientIds, heartbeats, and cancel-everything after missed heartbeats.

import assert from 'node:assert/strict';
import { connect, type Socket } from 'node:net';
import { test } from 'node:test';

import { EngineLink, type EngineOrder } from '../engineLink.ts';
import { decode, encode, type WireMessage } from '../protocol.ts';

const base = { v: 1 as const, ts: 1, rts: 1, lat: [] as number[] };
const place: WireMessage = {
  ...base,
  type: 'place',
  clientId: 'q-1',
  side: 'BUY',
  price: '100.5',
  qty: '0.1',
  postOnly: true,
};

function client(port: number): Promise<{ sock: Socket; received: WireMessage[] }> {
  return new Promise((resolve) => {
    const received: WireMessage[] = [];
    let buf = '';
    const sock = connect(port, '127.0.0.1', () => resolve({ sock, received }));
    sock.setEncoding('utf8');
    sock.on('data', (chunk: string) => {
      buf += chunk;
      let nl: number;
      while ((nl = buf.indexOf('\n')) >= 0) {
        received.push(decode(buf.slice(0, nl)));
        buf = buf.slice(nl + 1);
      }
    });
  });
}

const sleep = (ms: number): Promise<void> => new Promise((r) => setTimeout(r, ms));

test('a repeated clientId is forwarded once; invalid messages never reach the order path', async () => {
  const orders: EngineOrder[] = [];
  const errors: string[] = [];
  const link = new EngineLink({
    host: '127.0.0.1',
    port: 0,
    heartbeatMs: 1000,
    missedHeartbeats: 3,
    onOrder: (m) => orders.push(m),
    onEngineLost: () => {},
    onProtocolError: (e) => errors.push(e),
  });
  const port = await link.start();
  const { sock } = await client(port);
  sock.write(encode(place));
  sock.write(encode(place));
  sock.write(JSON.stringify({ ...place, clientId: 'q-2', postOnly: false }) + '\n'); // breaks the contract
  sock.write(encode({ ...base, type: 'cancel_all' }));
  await sleep(100);
  assert.deepEqual(
    orders.map((o) => o.type),
    ['place', 'cancel_all'],
  );
  assert.equal(errors.length, 1);
  sock.destroy();
  await link.stop();
});

test('heartbeats flow, and silence beyond the limit calls onEngineLost once', async () => {
  const lost: string[] = [];
  const link = new EngineLink({
    host: '127.0.0.1',
    port: 0,
    heartbeatMs: 40,
    missedHeartbeats: 3,
    onOrder: () => {},
    onEngineLost: (r) => lost.push(r),
  });
  const port = await link.start();
  const { sock, received } = await client(port);
  for (let i = 0; i < 4; i++) {
    sock.write(encode({ ...base, type: 'heartbeat' }));
    await sleep(40);
  }
  assert.equal(lost.length, 0); // engine alive
  assert.ok(received.some((m) => m.type === 'heartbeat'));
  assert.ok(received.every((m) => m.lat.length >= 1)); // the gateway stamped its hop
  await sleep(300); // engine silent for more than 3 heartbeats
  assert.equal(lost.length, 1);
  sock.destroy();
  await sleep(50);
  assert.equal(lost.length, 1); // a disconnect during the same silence does not signal again
  await link.stop();
});

test('refuses to listen on a non-local address', () => {
  assert.throws(
    () =>
      new EngineLink({
        host: '0.0.0.0',
        port: 0,
        heartbeatMs: 1000,
        missedHeartbeats: 3,
        onOrder: () => {},
        onEngineLost: () => {},
      }),
    /localhost/,
  );
});
