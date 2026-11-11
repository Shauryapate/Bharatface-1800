import { describe, expect, it } from 'vitest';
import { readConfig } from './config.js';

describe('readConfig', () => {
  it('defaults to private mode', () => {
    expect(readConfig({})).toEqual({ mode: 'private', apiBase: '', isDemo: false });
  });
  it('reads demo mode and trims trailing slashes', () => {
    const c = readConfig({ VITE_APP_MODE: 'demo', VITE_API_BASE_URL: 'https://api.example//' });
    expect(c).toEqual({ mode: 'demo', apiBase: 'https://api.example', isDemo: true });
  });
  it('rejects unknown modes', () => {
    expect(readConfig({ VITE_APP_MODE: 'admin' }).mode).toBe('private');
  });
  it('is frozen', () => {
    expect(Object.isFrozen(readConfig({}))).toBe(true);
  });
});
