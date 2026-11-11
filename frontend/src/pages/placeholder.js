import { card } from '../components/card.js';
import { h } from '../dom.js';
import { icon } from '../icons.js';

export function renderPlaceholder(container, route) {
  container.append(
    card({
      className: 'placeholder',
      children: [
        h('div', { class: 'placeholder-icon' }, icon(route.icon, 28)),
        h('p', { class: 'eyebrow' }, `Planned · Phase ${route.phase}`),
        h('h2', { class: 'placeholder-title' }, route.title),
        h('p', { class: 'muted' }, route.summary),
      ],
    }),
  );
}

export function renderNotFound(container) {
  container.append(
    card({
      className: 'placeholder',
      children: [
        h('h2', { class: 'placeholder-title' }, 'Page not found'),
        h('p', { class: 'muted' }, h('a', { href: '#/overview' }, 'Back to overview')),
      ],
    }),
  );
}
