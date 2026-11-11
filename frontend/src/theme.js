// Light/dark theme. Storage can be blocked (private windows, strict settings),
// so every access is guarded and the app works without it.
const KEY = 'bf-theme';

export function storedTheme(storage) {
  try {
    const value = storage?.getItem(KEY);
    return value === 'light' || value === 'dark' ? value : null;
  } catch {
    return null;
  }
}

export function resolveTheme(stored, prefersDark) {
  return stored ?? (prefersDark ? 'dark' : 'light');
}

export function saveTheme(storage, theme) {
  try {
    storage?.setItem(KEY, theme);
  } catch {
    /* storage unavailable: theme still applies for this visit */
  }
}

export function applyTheme(theme, root = document.documentElement) {
  root.dataset.theme = theme;
  return theme;
}

function safeLocalStorage() {
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function initTheme() {
  const prefersDark = window.matchMedia?.('(prefers-color-scheme: dark)').matches ?? false;
  return applyTheme(resolveTheme(storedTheme(safeLocalStorage()), prefersDark));
}

export function toggleTheme() {
  const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
  saveTheme(safeLocalStorage(), next);
  return applyTheme(next);
}
