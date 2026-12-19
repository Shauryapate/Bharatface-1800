import { describe, expect, it } from 'vitest';
import { ROUTES, routesForMode } from './data/routes.js';
import { PHASES } from './data/phases.js';
import { parseHash } from './router.js';

describe('parseHash', () => {
  it.each([
    ['', 'overview'],
    ['#', 'overview'],
    ['#/', 'overview'],
    ['#/benchmarks', 'benchmarks'],
    ['#benchmarks', 'benchmarks'],
    ['#/review?id=3', 'review'],
    ['#/studies/ageing', 'studies'],
  ])('%s -> %s', (hash, expected) => {
    expect(parseHash(hash)).toBe(expected);
  });
});

describe('routes', () => {
  it('have unique ids', () => {
    expect(new Set(ROUTES.map((r) => r.id)).size).toBe(ROUTES.length);
  });
  it('hide private-only pages in the demo', () => {
    const demo = routesForMode('demo').map((r) => r.id);
    expect(demo).not.toContain('review');
    expect(demo).not.toContain('volunteers');
    expect(routesForMode('private').length).toBe(ROUTES.length);
  });
  it('hide private-only pages for a missing or unknown mode (fail closed)', () => {
    for (const mode of [undefined, '', 'production', 'admin']) {
      expect(routesForMode(mode).map((r) => r.id)).toEqual(routesForMode('demo').map((r) => r.id));
    }
  });
  it('point at real plan phases', () => {
    const ids = new Set(PHASES.map((p) => p.id));
    for (const r of ROUTES.filter((x) => x.phase)) expect(ids.has(r.phase)).toBe(true);
  });
});

describe('phases', () => {
  it('match the 18-phase plan', () => {
    expect(PHASES.map((p) => p.id)).toEqual([...Array(18).keys()]);
    expect(PHASES.filter((p) => p.optional).map((p) => p.id)).toEqual([5, 16]);
  });
});
