import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';

import type { RawRecord } from '../types.ts';

export function readRecording(path: string): RawRecord[] {
  return gunzipSync(readFileSync(path))
    .toString('utf8')
    .split('\n')
    .filter((l) => l.length > 0)
    .map((l) => JSON.parse(l) as RawRecord);
}
