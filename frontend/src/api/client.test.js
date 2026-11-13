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

describe('api client, phase 6', () => {
  it('sends the CSRF header and JSON body on POST', async () => {
    const fetchImpl = vi.fn(() => Promise.resolve({ ok: true, status: 204 }));
    const api = createClient({ fetchImpl });
    await expect(api.login('a long password')).resolves.toBeNull();
    const [url, init] = fetchImpl.mock.calls[0];
    expect(url).toBe('/api/v1/auth/login');
    expect(init.method).toBe('POST');
    expect(init.headers['X-BF-Request']).toBe('1');
    expect(init.headers['Content-Type']).toBe('application/json');
    expect(JSON.parse(init.body)).toEqual({ password: 'a long password' });
    expect(init.credentials).toBe('same-origin');
  });

  it('does not send the CSRF header on GET', async () => {
    const fetchImpl = vi.fn(() => ok({}));
    await createClient({ fetchImpl }).reviewQueue();
    expect(fetchImpl.mock.calls[0][1].headers['X-BF-Request']).toBeUndefined();
  });

  it('builds review URLs from numbers only', async () => {
    const fetchImpl = vi.fn(() => ok({}));
    const api = createClient({ fetchImpl });
    await api.reviewItem('7/../../x');
    expect(fetchImpl.mock.calls[0][0]).toBe('/api/v1/review/items/NaN');
    await api.reviewDecide(3, 'cannot_tell', [1]);
    expect(fetchImpl.mock.calls[1][0]).toBe('/api/v1/review/items/3/decision');
  });

  it('uses fixed messages per status', async () => {
    const api = createClient({ fetchImpl: () => Promise.resolve({ ok: false, status: 429 }) });
    await expect(api.login('x')).rejects.toMatchObject({
      status: 429,
      message: expect.stringMatching(/wait/),
    });
  });
});
