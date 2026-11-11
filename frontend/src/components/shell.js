// Application frame: sidebar navigation, top bar, content area.
import { h } from '../dom.js';
import { icon } from '../icons.js';
import { toggleTheme } from '../theme.js';

export function createShell({ routes, mode }) {
  const groups = [...new Set(routes.map((r) => r.group))];
  const links = new Map();

  const nav = h(
    'nav',
    { class: 'nav', 'aria-label': 'Main' },
    groups.map((group) =>
      h(
        'div',
        { class: 'nav-group' },
        h('p', { class: 'nav-group-title' }, group),
        routes
          .filter((r) => r.group === group)
          .map((r) => {
            const link = h(
              'a',
              { class: 'nav-link', href: `#/${r.id}` },
              icon(r.icon),
              h('span', {}, r.title),
              r.phase ? h('span', { class: 'nav-phase' }, `P${r.phase}`) : null,
            );
            links.set(r.id, link);
            return link;
          }),
      ),
    ),
  );

  const sidebar = h(
    'aside',
    { class: 'sidebar', id: 'sidebar' },
    h(
      'a',
      { class: 'brand', href: '#/overview' },
      h('img', { src: '/favicon.svg', alt: '', width: 32, height: 32 }),
      h('span', {}, h('strong', {}, 'BharatFace'), h('small', {}, '1800 · research lab')),
    ),
    nav,
    h(
      'p',
      { class: 'sidebar-foot' },
      mode === 'demo' ? 'Synthetic data only' : 'Private · runs on this machine',
    ),
  );

  const title = h('h1', { class: 'page-title' }, '');
  const apiPill = h('span', { class: 'pill pill-muted', role: 'status' }, 'API: checking…');
  const themeButton = h(
    'button',
    { class: 'icon-button', type: 'button', 'aria-label': 'Toggle colour theme' },
    icon('Moon'),
  );
  const menuButton = h(
    'button',
    {
      class: 'icon-button menu-button',
      type: 'button',
      'aria-label': 'Open navigation',
      'aria-controls': 'sidebar',
      'aria-expanded': 'false',
    },
    icon('Menu'),
  );

  const setThemeIcon = (theme) =>
    themeButton.replaceChildren(icon(theme === 'dark' ? 'Sun' : 'Moon'));
  themeButton.addEventListener('click', () => setThemeIcon(toggleTheme()));
  setThemeIcon(document.documentElement.dataset.theme);

  const closeMenu = () => {
    document.body.classList.remove('nav-open');
    menuButton.setAttribute('aria-expanded', 'false');
  };
  menuButton.addEventListener('click', () => {
    const open = document.body.classList.toggle('nav-open');
    menuButton.setAttribute('aria-expanded', String(open));
  });
  nav.addEventListener('click', (event) => {
    if (event.target.closest('a')) closeMenu();
  });

  const header = h(
    'header',
    { class: 'topbar' },
    menuButton,
    title,
    h(
      'div',
      { class: 'topbar-actions' },
      h(
        'span',
        { class: `pill ${mode === 'demo' ? 'pill-warn' : 'pill-accent'}` },
        mode === 'demo' ? 'Public demo' : 'Private · local',
      ),
      apiPill,
      themeButton,
    ),
  );
  const main = h('main', { class: 'content', id: 'content', tabindex: '-1' });
  const root = h('div', { class: 'app' }, sidebar, h('div', { class: 'main-col' }, header, main));

  return {
    root,
    main,
    setRoute(route) {
      for (const [id, link] of links) {
        if (id === route?.id) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
      }
      title.textContent = route?.title ?? 'Not found';
      document.title = `${title.textContent} · BharatFace-1800`;
    },
    setApiStatus(state, text) {
      apiPill.className = `pill ${{ ok: 'pill-ok', error: 'pill-error' }[state] ?? 'pill-muted'}`;
      apiPill.textContent = text;
    },
  };
}
