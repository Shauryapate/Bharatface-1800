import { describe, expect, it } from 'vitest';
import { readConfig } from './config.js';

describe('readConfig', () => {
  it('fails closed to demo when nothing is set', () => {
    expect(readConfig({})).toEqual({ mode: 'demo', apiBase: '', isDemo: true });
    expect(readConfig(undefined).mode).toBe('demo');
  });
  it('derives the mode from Vite MODE when VITE_APP_MODE is absent', () => {
    expect(readConfig({ MODE: 'private' }).mode).toBe('private');
    expect(readConfig({ MODE: 'demo' }).mode).toBe('demo');
  });
  it('falls through an empty VITE_APP_MODE to MODE, then to demo', () => {
    expect(readConfig({ VITE_APP_MODE: '', MODE: 'private' }).mode).toBe('private');
    expect(readConfig({ VITE_APP_MODE: '' }).mode).toBe('demo');
  });
  it('prefers VITE_APP_MODE over MODE', () => {
    expect(readConfig({ VITE_APP_MODE: 'demo', MODE: 'private' }).mode).toBe('demo');
  });
  it('treats non-mode MODE values as demo', () => {
    expect(readConfig({ MODE: 'production' }).mode).toBe('demo');
    expect(readConfig({ MODE: 'development' }).mode).toBe('demo');
  });
  it('reads demo mode and trims trailing slashes', () => {
    const c = readConfig({ VITE_APP_MODE: 'demo', VITE_API_BASE_URL: 'https://api.example//' });
    expect(c).toEqual({ mode: 'demo', apiBase: 'https://api.example', isDemo: true });
  });
  it('rejects unknown modes as demo, even if MODE says private', () => {
    expect(readConfig({ VITE_APP_MODE: 'admin' }).mode).toBe('demo');
    expect(readConfig({ VITE_APP_MODE: 'admin', MODE: 'private' }).mode).toBe('demo');
  });
  it('is frozen', () => {
    expect(Object.isFrozen(readConfig({}))).toBe(true);
  });
});
