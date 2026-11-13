// The only module that talks to the backend. Pages never call fetch() directly,
// so the UI can be redesigned without touching how data is loaded.
//
// Session cookies are HttpOnly: this code never sees them. Requests go to the
// same origin (Vite proxies /api), so `credentials: 'same-origin'` sends the
// cookie. State-changing requests carry X-BF-Request: 1, the backend's CSRF
// check (a cross-site form cannot set a custom header).

export class ApiError extends Error {
  constructor(message, status = 0) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

export function createClient({ baseUrl = '', fetchImpl, timeoutMs = 8000 } = {}) {
  const doFetch = fetchImpl ?? ((...args) => globalThis.fetch(...args));

  async function request(method, path, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    const headers = { Accept: 'application/json' };
    if (method !== 'GET') {
      headers['X-BF-Request'] = '1';
      if (body !== undefined) headers['Content-Type'] = 'application/json';
    }
    try {
      const response = await doFetch(`${baseUrl}${path}`, {
        method,
        headers,
        body: body === undefined ? undefined : JSON.stringify(body),
        credentials: 'same-origin',
        signal: controller.signal,
      });
      if (!response.ok) throw new ApiError(messageFor(response.status), response.status);
      if (response.status === 204) return null;
      return await response.json();
    } catch (error) {
      if (error instanceof ApiError) throw error;
      if (error?.name === 'AbortError') throw new ApiError('Request timed out');
      throw new ApiError('API unreachable');
    } finally {
      clearTimeout(timer);
    }
  }

  const get = (path) => request('GET', path);
  const post = (path, body) => request('POST', path, body);

  return {
    get,
    post,
    health: () => get('/api/v1/health'),
    system: () => get('/api/v1/system'),
    demoInfo: () => get('/api/v1/demo/info'),
    session: () => get('/api/v1/auth/session'),
    login: (password) => post('/api/v1/auth/login', { password }),
    logout: () => post('/api/v1/auth/logout'),
    reviewQueue: () => get('/api/v1/review/queue'),
    reviewItem: (item) => get(`/api/v1/review/items/${Number(item)}`),
    reviewDecide: (item, verdict, marked = []) =>
      post(`/api/v1/review/items/${Number(item)}/decision`, { verdict, marked }),
  };
}

// Messages never echo the server's text: it is fixed per status here.
export function messageFor(status) {
  return (
    {
      401: 'Login required or wrong password',
      403: 'Request refused',
      404: 'Not found',
      422: 'The request was not accepted',
      429: 'Too many failed logins: wait a minute and try again',
      503: 'No password set yet',
    }[status] ?? `Request failed (${status})`
  );
}
