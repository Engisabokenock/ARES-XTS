// ARES-XTS dashboard: the typed API client (contract 4) and the live page (src/ui/, built by
// `npm run build` into dist/ and served by the API).

export { ApiError, DashboardClient } from './api.ts';
export {
  checkState,
  type Counters,
  type DashboardState,
  type Health,
  type ParamsSummary,
  type RiskState,
  type ShadowSummary,
  type WorkingOrder,
} from './types.ts';
export { History, sampleOf, type Sample } from './ui/history.ts';
