// Pure helpers for the review page: no DOM, no network, unit-tested.

export const VERDICT_LABELS = {
  all_same_person: 'All the same person',
  contains_other_person: 'Some photos show someone else',
  registration_differs: 'Registration is a different person',
  same_person: 'Same person',
  different_people: 'Different people',
  cannot_tell: "Can't tell",
};

export function verdictLabel(verdict) {
  return VERDICT_LABELS[verdict] ?? verdict;
}

// #/review/12 -> 12; anything else -> null
export function itemFromHash(hash) {
  const match = /^#\/review\/(\d{1,6})$/.exec(String(hash || ''));
  return match ? Number(match[1]) : null;
}

export function toggleMark(marked, index) {
  const next = new Set(marked);
  if (next.has(index)) next.delete(index);
  else next.add(index);
  return next;
}

// The next undecided item after `current`, wrapping around; null when all are decided.
export function nextUndecided(entries, current) {
  const open = entries.filter((e) => !e.decided).map((e) => e.item);
  if (!open.length) return null;
  return open.find((n) => n > current) ?? open[0];
}

// A verdict that says "someone else is here" without marks is allowed (the
// audit's own exclusions then stand); marks without that verdict are dropped.
export function decisionPayload(kind, verdict, marked) {
  const keepMarks = kind === 'identity' && verdict === 'contains_other_person';
  return { verdict, marked: keepMarks ? [...marked].sort((a, b) => a - b) : [] };
}

export function progressText(queue) {
  const pct = queue.items ? Math.round((100 * queue.decided) / queue.items) : 0;
  return `${queue.decided} of ${queue.items} decided (${pct} %)`;
}
