// Whether this process may send orders. Orders are off by default; mainnet
// additionally needs an explicit consent string in the environment, so a typo
// in a venue flag can never put real money at risk.

import { argValue } from '../config.ts';

export const MAINNET_CONSENT = 'I_UNDERSTAND_REAL_MONEY';

export function orderPermission(
  venue: string,
  argv: string[],
  env: NodeJS.ProcessEnv,
): { allowed: boolean; why: string } {
  const on = argValue(argv, 'orders') === 'on' || env.ARES_ORDERS === 'on';
  if (!on) return { allowed: false, why: 'orders are off (pass --orders on)' };
  if (venue === 'mainnet' && env.ALLOW_MAINNET_ORDERS !== MAINNET_CONSENT) {
    return { allowed: false, why: `mainnet orders need ALLOW_MAINNET_ORDERS=${MAINNET_CONSENT}` };
  }
  return { allowed: true, why: `orders on (${venue})` };
}
