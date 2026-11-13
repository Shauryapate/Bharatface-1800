import { describe, expect, it } from 'vitest';
import {
  decisionPayload,
  itemFromHash,
  nextUndecided,
  progressText,
  toggleMark,
  verdictLabel,
} from './review-model.js';

describe('review model', () => {
  it('reads the item number from the hash, nothing else', () => {
    expect(itemFromHash('#/review/12')).toBe(12);
    expect(itemFromHash('#/review')).toBeNull();
    expect(itemFromHash('#/review/12/x')).toBeNull();
    expect(itemFromHash('#/review/<img>')).toBeNull();
  });

  it('toggles marks without mutating', () => {
    const a = new Set([1]);
    const b = toggleMark(a, 2);
    expect([...b].sort()).toEqual([1, 2]);
    expect([...toggleMark(b, 1)]).toEqual([2]);
    expect([...a]).toEqual([1]);
  });

  it('finds the next undecided item, wrapping around', () => {
    const entries = [
      { item: 1, decided: false },
      { item: 2, decided: true },
      { item: 3, decided: false },
    ];
    expect(nextUndecided(entries, 1)).toBe(3);
    expect(nextUndecided(entries, 3)).toBe(1);
    expect(
      nextUndecided(
        entries.map((e) => ({ ...e, decided: true })),
        1,
      ),
    ).toBeNull();
  });

  it('keeps photo marks only with the matching verdict', () => {
    const marked = new Set([4, 2]);
    expect(decisionPayload('identity', 'contains_other_person', marked)).toEqual({
      verdict: 'contains_other_person',
      marked: [2, 4],
    });
    expect(decisionPayload('identity', 'all_same_person', marked).marked).toEqual([]);
    expect(decisionPayload('pair', 'same_person', marked).marked).toEqual([]);
  });

  it('labels and progress', () => {
    expect(verdictLabel('cannot_tell')).toBe("Can't tell");
    expect(verdictLabel('unknown')).toBe('unknown');
    expect(progressText({ items: 50, decided: 5 })).toBe('5 of 50 decided (10 %)');
    expect(progressText({ items: 0, decided: 0 })).toBe('0 of 0 decided (0 %)');
  });
});
