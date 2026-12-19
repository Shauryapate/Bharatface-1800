// Runtime configuration, fixed at build time by Vite mode files (.env.private / .env.demo) or --mode.
const MODES = new Set(['private', 'demo']);

// Fail closed: the mode comes from VITE_APP_MODE, else Vite's own MODE (--mode private|demo).
// A missing or unknown value is 'demo', never 'private'.
export function readConfig(env) {
  const raw = env?.VITE_APP_MODE || env?.MODE;
  const mode = MODES.has(raw) ? raw : 'demo';
  const apiBase = String(env?.VITE_API_BASE_URL || '').replace(/\/+$/, '');
  return Object.freeze({ mode, apiBase, isDemo: mode === 'demo' });
}

export const config = readConfig(import.meta.env);
