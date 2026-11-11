import { describe, expect, it, vi } from 'vitest';
import { h } from './dom.js';

describe('h()', () => {
  it('never parses text as HTML', () => {
    const el = h('div', {}, '<img src=x onerror=alert(1)>');
    expect(el.children.length).toBe(0);
    expect(el.textContent).toBe('<img src=x onerror=alert(1)>');
  });
  it('sets attributes, classes, data and handlers; skips empty values', () => {
    const click = vi.fn();
    const el = h(
      'button',
      { class: 'b', 'aria-label': 'x', dataset: { k: 'v' }, on: { click }, hidden: false },
      'go',
      null,
    );
    el.click();
    expect(el.className).toBe('b');
    expect(el.getAttribute('aria-label')).toBe('x');
    expect(el.dataset.k).toBe('v');
    expect(el.hasAttribute('hidden')).toBe(false);
    expect(click).toHaveBeenCalledOnce();
    expect(el.textContent).toBe('go');
  });
});
