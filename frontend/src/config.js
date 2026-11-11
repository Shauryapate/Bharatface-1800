// Runtime configuration, fixed at build time by Vite mode files (.env.private / .env.demo).
const MODES = new Set(['private', 'demo']);

export function readConfig(env) {
  const mode = MODES.has(env?.VITE_APP_MODE) ? env.VITE_APP_MODE : 'private';
  const apiBase = String(env?.VITE_API_BASE_URL || '').replace(/\/+$/, '');
  return Object.freeze({ mode, apiBase, isDemo: mode === 'demo' });
}

export const config = readConfig(import.meta.env);
