// Request signing matches Binance's documented example signatures.

import assert from 'node:assert/strict';
import { generateKeyPairSync, verify } from 'node:crypto';
import { test } from 'node:test';

import {
  Ed25519Signer,
  HmacSigner,
  queryString,
  signerFromEnv,
  signQuery,
  signWsParams,
  wsPayload,
} from '../orders/signing.ts';

// The key pair Binance publishes in its API documentation (not a real account).
const DOC_KEY = 'vmPUZE6mv9SD5VNHk4HlWFsOr6aKE2zvsw0MuIgwCIPy6utIco14y7Ju91duEh8A';
const DOC_SECRET = 'NhqPtmdSJYdKjVHjA7PZj4Mge3R5YNiP1e3UZjInClVN65XAbvqqM6A7H5fATj0j';

test('REST: HMAC-SHA256 of the documented query string', () => {
  const s = new HmacSigner(DOC_KEY, DOC_SECRET);
  const q = queryString({
    symbol: 'LTCBTC',
    side: 'BUY',
    type: 'LIMIT',
    timeInForce: 'GTC',
    quantity: 1,
    price: 0.1,
    recvWindow: 5000,
    timestamp: 1499827319559,
  });
  assert.equal(
    q,
    'symbol=LTCBTC&side=BUY&type=LIMIT&timeInForce=GTC&quantity=1&price=0.1&recvWindow=5000&timestamp=1499827319559',
  );
  assert.equal(s.sign(q), 'c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71');
  assert.equal(
    signQuery(s, {
      symbol: 'LTCBTC',
      side: 'BUY',
      type: 'LIMIT',
      timeInForce: 'GTC',
      quantity: 1,
      price: 0.1,
      recvWindow: 5000,
      timestamp: 1499827319559,
    }),
    `${q}&signature=c8db56825ae71d6d79447849e617115f4a920fa2acdcab2b053c4b2838bd6b71`,
  );
});

test('WebSocket API: parameters sorted by name, documented signature', () => {
  const s = new HmacSigner(DOC_KEY, DOC_SECRET);
  const params = {
    symbol: 'BTCUSDT',
    side: 'SELL',
    type: 'LIMIT',
    timeInForce: 'GTC',
    quantity: '0.01000000',
    price: '52000.00',
    recvWindow: 100,
    timestamp: 1645423376532,
    apiKey: DOC_KEY,
  };
  assert.equal(
    wsPayload(params),
    `apiKey=${DOC_KEY}&price=52000.00&quantity=0.01000000&recvWindow=100&side=SELL&symbol=BTCUSDT&timeInForce=GTC&timestamp=1645423376532&type=LIMIT`,
  );
  const signed = signWsParams(s, params);
  assert.equal(signed.signature, 'aa1b5712c094bc4e57c05a1a5c1fd8d88dcd628338ea863fec7b88e59fe2db24');
  assert.equal(wsPayload(signed), wsPayload(params)); // signature itself is never part of the payload
});

test('Ed25519: base64 signature over the UTF-8 payload verifies with the public key', () => {
  const { privateKey, publicKey } = generateKeyPairSync('ed25519');
  const pem = privateKey.export({ type: 'pkcs8', format: 'pem' }).toString();
  const s = new Ed25519Signer('key', pem);
  const payload = 'apiKey=key&timestamp=1';
  const sig = s.sign(payload);
  assert.match(sig, /^[A-Za-z0-9+/]+=*$/);
  assert.ok(verify(null, Buffer.from(payload), publicKey, Buffer.from(sig, 'base64')));
  const rsa = generateKeyPairSync('rsa', { modulusLength: 1024 })
    .privateKey.export({ type: 'pkcs8', format: 'pem' })
    .toString();
  assert.throws(() => new Ed25519Signer('key', rsa), /not an Ed25519 key/);
});

test('query values are percent-encoded; undefined values are skipped', () => {
  assert.equal(queryString({ a: 'x y', b: undefined, c: "it's(1)*!" }), 'a=x%20y&c=it%27s%281%29%2A%21');
});

test('keys come from the environment only, and missing keys are an error', () => {
  const s = signerFromEnv('BINANCE_TESTNET', { BINANCE_TESTNET_API_KEY: 'k', BINANCE_TESTNET_API_SECRET: 's' });
  assert.equal(s.kind, 'hmac');
  assert.throws(() => signerFromEnv('BINANCE_TESTNET', {}), /API_KEY is not set/);
  assert.throws(() => signerFromEnv('BINANCE_TESTNET', { BINANCE_TESTNET_API_KEY: 'k' }), /API_SECRET/);
  assert.throws(() => new HmacSigner('', 's'));
});
