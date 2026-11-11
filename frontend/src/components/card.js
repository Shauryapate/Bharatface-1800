import { h } from '../dom.js';
import { icon } from '../icons.js';

export function card({ title, iconName, children = [], className = '' }) {
  return h(
    'section',
    { class: `card ${className}`.trim() },
    title ? h('h2', { class: 'card-title' }, iconName ? icon(iconName, 16) : null, title) : null,
    children,
  );
}

export function stat(label, value, hint) {
  return h(
    'div',
    { class: 'stat' },
    h('p', { class: 'stat-label' }, label),
    h('p', { class: 'stat-value' }, value),
    hint ? h('p', { class: 'stat-hint' }, hint) : null,
  );
}
