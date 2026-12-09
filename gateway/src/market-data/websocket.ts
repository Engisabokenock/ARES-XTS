// WebSocket with a silence watchdog and exponential reconnect back-off.
// Reconnects after `watchdogMs` without a message; back-off doubles from
// `minBackoffMs` up to `maxBackoffMs` (config/base.json: recorder.*).

export interface StreamHandlers {
  onOpen(): void;
  onMessage(data: string, tRecv: number): void;
  onClose(reason: string): void;
  onWatchdog(): void;
}

export interface StreamOptions {
  watchdogMs: number;
  minBackoffMs: number;
  maxBackoffMs: number;
  WebSocketImpl?: typeof WebSocket;
  now?: () => number;
}

export class ReconnectingStream {
  private ws: WebSocket | null = null;
  private running = false;
  private attempt = 0;
  private lastMsg = 0;
  private watchdog: ReturnType<typeof setInterval> | null = null;
  private retry: ReturnType<typeof setTimeout> | null = null;
  private readonly watchdogMs: number;
  private readonly minBackoffMs: number;
  private readonly maxBackoffMs: number;
  private readonly WS: typeof WebSocket;
  private readonly now: () => number;

  constructor(
    private readonly url: string,
    private readonly handlers: StreamHandlers,
    opts: StreamOptions,
  ) {
    this.watchdogMs = opts.watchdogMs;
    this.minBackoffMs = opts.minBackoffMs;
    this.maxBackoffMs = opts.maxBackoffMs;
    this.WS = opts.WebSocketImpl ?? WebSocket;
    this.now = opts.now ?? Date.now;
  }

  start(): void {
    this.running = true;
    this.connect();
    this.watchdog = setInterval(() => this.checkSilence(), Math.min(1_000, this.watchdogMs));
  }

  stop(): void {
    this.running = false;
    if (this.watchdog) clearInterval(this.watchdog);
    if (this.retry) clearTimeout(this.retry);
    this.ws?.close();
    this.ws = null;
  }

  backoffMs(attempt: number): number {
    return Math.min(this.maxBackoffMs, this.minBackoffMs * 2 ** attempt);
  }

  private connect(): void {
    const ws = new this.WS(this.url);
    this.ws = ws;
    this.lastMsg = this.now();
    ws.onopen = () => {
      this.attempt = 0;
      this.handlers.onOpen();
    };
    ws.onmessage = (ev: MessageEvent) => {
      this.lastMsg = this.now();
      this.handlers.onMessage(String(ev.data), this.lastMsg);
    };
    let failed = false;
    ws.onerror = () => {
      // close() on a socket whose handshake failed fires `error` again: close once only.
      if (failed) return;
      failed = true;
      ws.close();
    };
    ws.onclose = (ev: CloseEvent) => {
      if (this.ws !== ws) return;
      this.ws = null;
      this.handlers.onClose(`code ${ev.code}${ev.reason ? `: ${ev.reason}` : ''}`);
      if (!this.running) return;
      const delay = this.backoffMs(this.attempt++);
      this.retry = setTimeout(() => this.running && this.connect(), delay);
    };
  }

  private checkSilence(): void {
    if (this.ws && this.now() - this.lastMsg > this.watchdogMs) {
      this.handlers.onWatchdog();
      this.ws.close();
    }
  }
}
