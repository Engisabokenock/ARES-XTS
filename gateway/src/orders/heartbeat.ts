// Engine heartbeat watch. The engine sends `heartbeat` every wire.heartbeat_s;
// after wire.missed_heartbeats intervals with no message at all from the engine,
// the gateway must cancel every open order. The monitor is a pure state machine
// over an injected clock so the rule can be tested exactly: it fires once per
// silence, re-arms on the next message, and never fires while nothing is armed.

export interface HeartbeatOptions {
  intervalMs: number;
  missed: number; // silent intervals tolerated; the next one trips
}

export class HeartbeatMonitor {
  private last: number | null = null;
  private tripped = false;

  constructor(private readonly o: HeartbeatOptions) {
    if (!(o.intervalMs > 0) || !Number.isInteger(o.missed) || o.missed < 1) {
      throw new Error('heartbeat: intervalMs must be > 0 and missed an integer >= 1');
    }
  }

  get limitMs(): number {
    return this.o.missed * this.o.intervalMs;
  }

  get armed(): boolean {
    return this.last !== null;
  }

  // Any message from the engine counts as a sign of life.
  beat(now: number): void {
    this.last = now;
    this.tripped = false;
  }

  // Engine gone (socket closed): stop watching until it comes back.
  disarm(): void {
    this.last = null;
  }

  // True exactly once when the silence first exceeds the limit.
  check(now: number): boolean {
    if (this.last === null || this.tripped) return false;
    if (now - this.last > this.limitMs) {
      this.tripped = true;
      return true;
    }
    return false;
  }

  // Marks the current silence as already handled (for example the socket closed
  // and the caller has cancelled everything): a later check must not fire again.
  markTripped(): void {
    this.tripped = true;
  }
}

// Wires a monitor's trip to "cancel all open orders". The cancel is retried on
// failure until it succeeds or the engine comes back, because an engine that
// is gone must never leave quotes resting on the book.
export interface CancelAllOnSilenceOptions {
  cancelAll: (reason: string) => Promise<void>;
  retryMs: number;
  log?: (msg: string) => void;
}

export class CancelAllOnSilence {
  private generation = 0;

  constructor(private readonly o: CancelAllOnSilenceOptions) {}

  // Called when the engine is lost. Returns once the cancel succeeded (or was superseded).
  async trip(reason: string): Promise<void> {
    const gen = ++this.generation;
    for (let attempt = 0; gen === this.generation; attempt++) {
      try {
        await this.o.cancelAll(reason);
        this.o.log?.(`engine lost (${reason}): all open orders cancelled`);
        return;
      } catch (e) {
        this.o.log?.(`engine lost (${reason}): cancel-all attempt ${attempt + 1} failed: ${String(e)}`);
        await new Promise((r) => setTimeout(r, this.o.retryMs));
      }
    }
  }

  // The engine is back: stop retrying an outstanding cancel-all loop.
  // (Reconciliation then decides what stays open.)
  recovered(): void {
    this.generation++;
  }
}
