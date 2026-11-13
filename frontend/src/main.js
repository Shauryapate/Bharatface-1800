import '@fontsource-variable/inter';
import './styles/tokens.css';
import './styles/base.css';
import './styles/layout.css';
import './styles/components.css';

import { createClient } from './api/client.js';
import { createShell } from './components/shell.js';
import { config } from './config.js';
import { routesForMode } from './data/routes.js';
import { clear } from './dom.js';
import { renderOverview } from './pages/overview.js';
import { renderNotFound, renderPlaceholder } from './pages/placeholder.js';
import { renderReview } from './pages/review.js';
import { createRouter } from './router.js';
import { initTheme } from './theme.js';

initTheme();

// Demo APIs on free hosting may be asleep; allow them time to wake.
const api = createClient({ baseUrl: config.apiBase, timeoutMs: config.isDemo ? 30000 : 8000 });
const routes = routesForMode(config.mode);
const shell = createShell({ routes, mode: config.mode });
document.getElementById('app').replaceChildren(shell.root);

async function refreshApiStatus() {
  try {
    const health = await api.health();
    shell.setApiStatus('ok', `API online · v${health.version}`);
  } catch (error) {
    shell.setApiStatus('error', `API: ${error.message}`);
  }
}

createRouter(routes, (route) => {
  shell.setRoute(route);
  clear(shell.main);
  if (!route) renderNotFound(shell.main);
  else if (route.id === 'overview') renderOverview(shell.main, { api, config });
  else if (route.id === 'review' && !config.isDemo) renderReview(shell.main, { api });
  else renderPlaceholder(shell.main, route);
  shell.main.focus({ preventScroll: true });
}).start();

refreshApiStatus();
