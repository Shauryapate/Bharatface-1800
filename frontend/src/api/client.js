// The only module that talks to the backend. Pages never call fetch() directly,
// so the UI can be redesigned without touching how data is loaded.

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function createClient({ baseUrl = '', fetchImpl, timeoutMs = 8000 } = {}) {
  const doFetch = fetchImpl ?? ((...args) => globalThis.fetch(...args));

  async function get(path) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await doFetch(`${baseUrl}${path}`, {
        headers: { Accept: 'application/json' },
        credentials: 'same-origin',
        signal: controller.signal,
      });
      if (!response.ok) throw new ApiError(`Request failed (${response.status})`, response.status);
      return await response.json();
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (error?.name === 'AbortError') throw new ApiError('Request timed out');
      throw new ApiError('API unreachable');
    } finally {
      clearTimeout(timer);
    }
  }

  return {
    get,
    health: () => get('/api/v1/health'),
    system: () => get('/api/v1/system'),
    demoInfo: () => get('/api/v1/demo/info'),
  };
}
