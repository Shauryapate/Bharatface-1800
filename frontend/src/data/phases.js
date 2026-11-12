// Mirrors docs/08_DEVELOPMENT_PLAN.md section 5. Update both together.
export const PHASES = [
  { id: 0, title: 'Planning', status: 'done' },
  { id: 1, title: 'Environment & foundation', status: 'done' },
  { id: 2, title: 'Data layer', status: 'done' },
  { id: 3, title: 'Face alignment', status: 'done' },
  { id: 4, title: 'Embeddings, metrics & pretrained benchmark', status: 'planned' },
  { id: 5, title: 'Public-data sanity check', status: 'planned', optional: true },
  { id: 6, title: 'Noise audit & secure review interface', status: 'planned' },
  { id: 7, title: 'Core studies', status: 'planned' },
  { id: 8, title: 'Quality study', status: 'planned' },
  { id: 9, title: 'Learned components on embeddings', status: 'planned' },
  { id: 10, title: 'Fine-tuning decision', status: 'planned' },
  { id: 11, title: 'Model export & final evaluation', status: 'planned' },
  { id: 12, title: 'Enrolment & inference service', status: 'planned' },
  { id: 13, title: 'Personal/family generalisation test', status: 'planned' },
  { id: 14, title: 'Professional local dashboard', status: 'planned' },
  { id: 15, title: 'Public demo & deployment design', status: 'planned' },
  { id: 16, title: 'Local LLM report writer', status: 'planned', optional: true },
  { id: 17, title: 'Private completion & archival', status: 'planned' },
];

// The last completed phase, so no page hard-codes a phase number.
export const CURRENT_PHASE = Math.max(
  ...PHASES.filter((p) => p.status === 'done').map((p) => p.id),
);
export const PHASE_LABEL = `${CURRENT_PHASE} of ${PHASES.length - 1}`;
