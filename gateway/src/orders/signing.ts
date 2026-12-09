// Request signing for Binance SIGNED endpoints.
//
// REST: the signature is computed over the exact query string sent (parameters
// in the order given), then appended as `signature`. WebSocket API: the payload
// is every parameter except `signature`, sorted by name, joined as key=value&...
// HMAC-SHA256 signatures are lowercase hex; Ed25519 signatures are base64 of the
// signature over the UTF-8 payload. Both match Binance's documented examples
// (tests/signing.test.ts). Keys come from the environment only, never a file
// in the repository.

import { createHmac, createPrivateKey, type KeyObject, sign as edSign } from 'node:crypto';

export type ParamValue = string | number | boolean;
export type Params = Record<string, ParamValue | undefined>;

export interface Signer {
  readonly apiKey: string;
  readonly kind: 'hmac' | 'ed25519';
  sign(payload: string): string;
}

export class HmacSigner implements Signer {
  readonly kind = 'hmac';
  constructor(
    readonly apiKey: string,
    private readonly secret: string,
  ) {
    if (!apiKey || !secret) throw new Error('HMAC signer: API key and secret are required');
  }
  sign(payload: string): string {
    return createHmac('sha256', this.secret).update(payload, 'utf8').digest('hex');
  }
}

export class Ed25519Signer implements Signer {
  readonly kind = 'ed25519';
  private readonly key: KeyObject;
  constructor(
    readonly apiKey: string,
    privateKeyPem: string,
  ) {
    if (!apiKey) throw new Error('Ed25519 signer: API key is required');
    this.key = createPrivateKey(privateKeyPem);
    if (this.key.asymmetricKeyType !== 'ed25519') throw new Error('Ed25519 signer: the key is not an Ed25519 key');
  }
  sign(payload: string): string {
    return edSign(null, Buffer.from(payload, 'utf8'), this.key).toString('base64');
  }
}

// RFC 3986 percent-encoding of one value (what Binance expects in a query string).
function enc(v: string): string {
  return encodeURIComponent(v).replace(/[!'()*]/g, (c) => `%${c.charCodeAt(0).toString(16).toUpperCase()}`);
}

// key=value&... in the order given; undefined values are skipped.
export function queryString(params: Params): string {
  return Object.entries(params)
    .filter(([, v]) => v !== undefined)
    .map(([k, v]) => `${k}=${enc(String(v))}`)
    .join('&');
}

// REST: returns the full signed query string (payload + &signature=...).
export function signQuery(signer: Signer, params: Params): string {
  const q = queryString(params);
  return `${q}&signature=${enc(signer.sign(q))}`;
}

// WebSocket API: the payload Binance signs (sorted, unencoded values) and the params with `signature` added.
export function wsPayload(params: Params): string {
  return Object.keys(params)
    .filter((k) => k !== 'signature' && params[k] !== undefined)
    .sort()
    .map((k) => `${k}=${String(params[k])}`)
    .join('&');
}

export function signWsParams(signer: Signer, params: Params): Record<string, ParamValue> {
  const out: Record<string, ParamValue> = {};
  for (const [k, v] of Object.entries(params)) if (v !== undefined) out[k] = v;
  out.signature = signer.sign(wsPayload(params));
  return out;
}

// Reads keys from the environment for a venue: HMAC (…_API_KEY + …_API_SECRET)
// or Ed25519 (…_API_KEY + …_PRIVATE_KEY_PEM, the PEM itself or a file path via …_PRIVATE_KEY_FILE).
export function signerFromEnv(
  prefix: string,
  env: NodeJS.ProcessEnv = process.env,
  readFile: (p: string) => string = () => {
    throw new Error('no file reader');
  },
): Signer {
  const key = env[`${prefix}_API_KEY`];
  if (!key) throw new Error(`${prefix}_API_KEY is not set`);
  const pem =
    env[`${prefix}_PRIVATE_KEY_PEM`] ??
    (env[`${prefix}_PRIVATE_KEY_FILE`] ? readFile(env[`${prefix}_PRIVATE_KEY_FILE`]!) : undefined);
  if (pem) return new Ed25519Signer(key, pem);
  const secret = env[`${prefix}_API_SECRET`];
  if (!secret) throw new Error(`${prefix}_API_SECRET (or ${prefix}_PRIVATE_KEY_PEM) is not set`);
  return new HmacSigner(key, secret);
}
