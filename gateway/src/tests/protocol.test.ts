// Contract 2 on the gateway side: the same fixtures the Python side checks.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

import { decode, encode, ProtocolError, validateMessage, type WireMessage } from '../protocol.ts';

const contracts = new URL('../../../docs/contracts/', import.meta.url);
const lines = (name: string): unknown[] =>
  readFileSync(new URL(name, contracts), 'utf8')
    .split('\n')
    .filter((l) => l.length > 0)
    .map((l) => JSON.parse(l) as unknown);

const VALID = lines('wire_valid.jsonl') as WireMessage[];
const INVALID = lines('wire_invalid.jsonl') as { why: string; msg: unknown }[];

test('fixtures cover every message type in the schema', () => {
  const schema = JSON.parse(readFileSync(new URL('wire.schema.json', contracts), 'utf8')) as {
    properties: { type: { enum: string[] } };
  };
  assert.deepEqual(new Set(VALID.map((m) => m.type)), new Set(schema.properties.type.enum));
});

for (const msg of VALID) {
  test(`valid: ${msg.type}`, () => {
    assert.equal(validateMessage(msg), null);
    assert.deepEqual(decode(encode(msg)), msg);
  });
}

for (const c of INVALID) {
  test(`invalid: ${c.why}`, () => {
    assert.notEqual(validateMessage(c.msg), null);
    assert.throws(() => encode(c.msg as WireMessage), ProtocolError);
  });
}

test('decode rejects non-JSON', () => {
  assert.throws(() => decode('not json'), ProtocolError);
});
