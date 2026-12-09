// Client for the dashboard API (contract 4). The API listens on localhost and
// is reached over an SSH tunnel or a TLS reverse proxy.

import { checkState, type DashboardState, type ParamsSummary } from './types.ts';

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

export class DashboardClient {
  constructor(
    private readonly baseUrl: string,
    private readonly token?: string,
    // Bound: a browser refuses window.fetch called as a method of another object.
    private readonly fetchImpl: typeof fetch = globalThis.fetch.bind(globalThis),
  ) {}

  async state(): Promise<DashboardState> {
    const body = await this.getJson('/api/state');
    const problem = checkState(body);
    if (problem) throw new ApiError(0, `state breaks the contract: ${problem}`);
    return body as DashboardState;
  }

  async params(): Promise<ParamsSummary> {
    return (await this.getJson('/api/params')) as ParamsSummary;
  }

  kill(reason: string): Promise<void> {
    return this.post('/api/kill', { reason });
  }

  resume(): Promise<void> {
    return this.post('/api/resume', {});
  }

  // Server-sent events: calls onState for each event until the signal aborts.
  async stream(onState: (s: DashboardState) => void, signal: AbortSignal): Promise<void> {
    const res = await this.fetchImpl(this.baseUrl + '/api/stream', { signal });
    if (!res.ok || !res.body) throw new ApiError(res.status, 'stream unavailable');
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = '';
    try {
      for (;;) {
        const { value, done } = await reader.read();
        if (done) return;
        buf += value;
        let sep: number;
        while ((sep = buf.indexOf('\n\n')) >= 0) {
          const event = buf.slice(0, sep);
          buf = buf.slice(sep + 2);
          const data = event
            .split('\n')
            .filter((l) => l.startsWith('data: '))
            .map((l) => l.slice(6))
            .join('\n');
          if (!data) continue;
          const body: unknown = JSON.parse(data);
          if (checkState(body) === null) onState(body as DashboardState);
        }
      }
    } catch (e) {
      if (signal.aborted) return;
      throw e;
    }
  }

  private async getJson(path: string): Promise<unknown> {
    const res = await this.fetchImpl(this.baseUrl + path);
    if (!res.ok) throw new ApiError(res.status, `${path}: HTTP ${res.status}`);
    return res.json() as Promise<unknown>;
  }

  private async post(path: string, body: unknown): Promise<void> {
    if (!this.token) throw new ApiError(401, 'a bearer token is required for kill and resume');
    const res = await this.fetchImpl(this.baseUrl + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${this.token}` },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new ApiError(res.status, `${path}: HTTP ${res.status}`);
  }
}
