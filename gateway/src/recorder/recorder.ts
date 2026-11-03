// Daily recordings: data/raw/<SYMBOL>/<YYYY-MM-DD>.ndjson.gz, one file per UTC day.
// Restarting on the same day appends a new gzip member, which gzip readers
// treat as one stream. A sync-flush runs every minute (configurable), so a
// crash loses at most that much, and the Python reader tolerates a truncated tail.

import { createWriteStream, mkdirSync, type WriteStream } from 'node:fs';
import { join } from 'node:path';
import { createGzip, type Gzip } from 'node:zlib';

import { RECORD_FORMAT_VERSION, type RawRecord } from '../types.ts';

export function utcDay(tMs: number): string {
  return new Date(tMs).toISOString().slice(0, 10);
}

export interface RecorderOptions {
  dir: string;
  symbol: string;
  venue: string;
  flushMs: number; // 0 disables the periodic sync-flush
  // Called right after a new day's file is opened, so the caller can write a
  // snapshot of its local book and keep every file self-contained.
  onRotate?: (day: string, t: number) => void;
}

export class DailyRecorder {
  day: string | null = null;
  records = 0;
  private gz: Gzip | null = null;
  private file: WriteStream | null = null;
  private closing: Promise<void>[] = [];
  private flushTimer: ReturnType<typeof setInterval> | null = null;

  constructor(private readonly opts: RecorderOptions) {
    const flushMs = opts.flushMs;
    if (flushMs > 0) {
      this.flushTimer = setInterval(() => this.gz?.flush(), flushMs);
      this.flushTimer.unref();
    }
  }

  pathFor(day: string): string {
    return join(this.opts.dir, this.opts.symbol.toUpperCase(), `${day}.ndjson.gz`);
  }

  write(rec: RawRecord): void {
    const day = utcDay(rec.t);
    if (day !== this.day) this.rotate(day, rec.t);
    this.gz!.write(JSON.stringify(rec) + '\n');
    this.records += 1;
  }

  private rotate(day: string, t: number): void {
    this.closeCurrent();
    mkdirSync(join(this.opts.dir, this.opts.symbol.toUpperCase()), { recursive: true });
    this.file = createWriteStream(this.pathFor(day), { flags: 'a' });
    this.gz = createGzip();
    this.gz.pipe(this.file);
    this.day = day;
    this.write({
      k: 'meta',
      t,
      symbol: this.opts.symbol.toUpperCase(),
      venue: this.opts.venue,
      version: RECORD_FORMAT_VERSION,
    });
    this.opts.onRotate?.(day, t);
  }

  private closeCurrent(): void {
    const file = this.file;
    if (!this.gz || !file) return;
    this.closing.push(
      new Promise<void>((resolve, reject) => {
        file.on('finish', () => resolve());
        file.on('error', reject);
      }),
    );
    this.gz.end();
    this.gz = null;
    this.file = null;
  }

  async close(): Promise<void> {
    if (this.flushTimer) clearInterval(this.flushTimer);
    this.closeCurrent();
    await Promise.all(this.closing);
    this.closing = [];
  }
}
