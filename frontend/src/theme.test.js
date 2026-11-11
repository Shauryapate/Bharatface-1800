import { describe, expect, it } from 'vitest';
import { applyTheme, resolveTheme, saveTheme, storedTheme } from './theme.js';

const throwing = {
  getItem() {
    throw new Error('blocked');
  },
  setItem() {
    throw new Error('blocked');
  },
};

describe('theme', () => {
  it('prefers a stored choice, then the system setting', () => {
    expect(resolveTheme('light', true)).toBe('light');
    expect(resolveTheme(null, true)).toBe('dark');
    expect(resolveTheme(null, false)).toBe('light');
  });
  it('ignores junk and blocked storage', () => {
    expect(storedTheme({ getItem: () => 'purple' })).toBeNull();
    expect(storedTheme(throwing)).toBeNull();
    expect(() => saveTheme(throwing, 'dark')).not.toThrow();
  });
  it('applies to the root element', () => {
    const root = document.createElement('html');
    expect(applyTheme('dark', root)).toBe('dark');
    expect(root.dataset.theme).toBe('dark');
  });
});
