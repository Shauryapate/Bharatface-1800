import { describe, expect, it } from 'vitest';

import { CURRENT_PHASE, PHASE_LABEL, PHASES } from './phases.js';

describe('phases', () => {
  it('derives the current phase from the last completed one', () => {
    expect(CURRENT_PHASE).toBe(3);
    expect(PHASE_LABEL).toBe('3 of 17');
  });

  it('lists every plan phase once, in order', () => {
    expect(PHASES.map((p) => p.id)).toEqual(Array.from({ length: 18 }, (_, i) => i));
  });
});
