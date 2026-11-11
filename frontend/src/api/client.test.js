import { describe, expect, it, vi } from 'vitest';
import { ApiError, createClient } from './client.js';

const ok = (body) => Promise.resolve({ ok: true, status: 200, json: () => Promise.resolve(body) });

describe('api client', () => {
  it('joins base URL and path and parses JSON', async () => {
    const fetchImpl = vi.fn(() => ok({ status: 'ok' }));
    const api = createClient({ baseUrl: 'https://api.example', fetchImpl });
    await expect(api.health()).resolves.toEqual({ status: 'ok' });
    expect(fetchImpl.mock.calls[0][0]).toBe('https://api.example/api/v1/health');
  });

  it('turns HTTP errors into ApiError with status', async () => {
    const api = createClient({ fetchImpl: () => Promise.resolve({ ok: false, status: 404 }) });
    await expect(api.system()).rejects.toMatchObject({ name: 'ApiError', status: 404 });
  });

  it('hides network error details', async () => {
    const api = createClient({ fetchImpl: () => Promise.reject(new TypeError('/secret/path')) });
    const error = await api.health().catch((e) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect(error.message).toBe('API unreachable');
  });

  it('times out', async () => {
    const fetchImpl = (_url, { signal }) =>
      new Promise((_resolve, reject) => {
        signal.addEventListener('abort', () =>
          reject(Object.assign(new Error('aborted'), { name: 'AbortError' })),
        );
      });
    const api = createClient({ fetchImpl, timeoutMs: 10 });
    await expect(api.health()).rejects.toThrow('Request timed out');
  });
});
