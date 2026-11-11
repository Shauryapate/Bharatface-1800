// Hash router (#/overview). Hash routing needs no server rewrite rules, so the
// same build works on localhost and on static hosting.

export function parseHash(hash, fallback = 'overview') {
  const id = String(hash || '')
    .replace(/^#\/?/, '')
    .split(/[?/]/)[0]
    .trim();
  return id || fallback;
}

export function createRouter(routes, onChange, fallback = 'overview') {
  const byId = new Map(routes.map((route) => [route.id, route]));
  const render = () => onChange(byId.get(parseHash(window.location.hash, fallback)) ?? null);
  return {
    start() {
      window.addEventListener('hashchange', render);
      render();
    },
    stop() {
      window.removeEventListener('hashchange', render);
    },
  };
}
